"""Miranha FC — jogador autônomo para o duelo RoboCup Soccer 2D."""
import argparse
import cmath
import math
import re
import socket

DEG = math.pi / 180
OBJECT = re.compile(r'\(\(([^()]*)\)\s+([^()]*)\)')
FLAGS = {"f c": 0j, "f c t": -34j, "f c b": 34j}
for side, sign in (("l", -1), ("r", 1)):
    FLAGS["g " + side] = complex(52.5 * sign, 0)
    FLAGS["f p " + side + " c"] = complex(36 * sign, 0)
    for edge, vertical in (("t", -1), ("b", 1)):
        FLAGS[f"f {side} {edge}"] = complex(52.5 * sign, 34 * vertical)
        FLAGS[f"f g {side} {edge}"] = complex(52.5 * sign, 7.01 * vertical)
        FLAGS[f"f p {side} {edge}"] = complex(36 * sign, 20.16 * vertical)
        for n in range(10, 51, 10):
            FLAGS[f"f {edge} {side} {n}"] = complex(n * sign, 39 * vertical)
        for n in range(10, 31, 10):
            FLAGS[f"f {side} {edge} {n}"] = complex(57.5 * sign, n * vertical)
        FLAGS[f"f {edge} 0"] = complex(0, 39 * vertical)
        FLAGS[f"f {side} 0"] = complex(57.5 * sign, 0)


def limit(x, low, high):
    return min(high, max(low, x))


def angle(z):
    return cmath.phase(z) / DEG


def observations(msg):
    result = {}
    for name, data in OBJECT.findall(msg):
        parts = data.split()
        if len(parts) >= 2:
            try:
                result[{"B":"b","P":"p"}.get(name,name)] = cmath.rect(float(parts[0]), float(parts[1]) * DEG)
            except ValueError:
                continue
    return result


def locate(objects, side):
    """Weighted rigid alignment of observed landmarks to field coordinates."""
    pairs = [(v, side * FLAGS[k], 1 / (1 + abs(v) / 10) ** 2)
             for k, v in objects.items() if k in FLAGS]
    # A visible touchline or goal line gives the direction of its outward normal.
    # Use that heading to locate from even a single identified landmark.
    normals = {"l r":1, "l l":-1, "l b":1j, "l t":-1j}
    for name, normal in normals.items():
        if name not in objects or not pairs:
            continue
        tangent = angle(objects[name])
        if abs(tangent)<1:
            continue
        offset = tangent-math.copysign(90,tangent)
        rotation = side*normal*cmath.rect(1,-offset*DEG)
        weight_sum = sum(weight for _,_,weight in pairs)
        position = sum(weight*(p-v*rotation) for v,p,weight in pairs)/weight_sum
        if abs(position.real)<53.5 and abs(position.imag)<35:
            return position,rotation
    if len(pairs) < 2:
        return None
    w = sum(weight for _, _, weight in pairs)
    local = sum(v * weight for v, _, weight in pairs) / w
    field = sum(p * weight for _, p, weight in pairs) / w
    rot = sum(weight * (v-local).conjugate() * (p-field) for v, p, weight in pairs)
    if abs(rot) < 0.5:
        return None
    rot /= abs(rot)
    return field - local * rot, rot


class Tendencies:
    """Online estimates. One sample per observed release or possession."""
    def __init__(self):
        self.left = self.right = 2.0
        self.press = self.space = 2.0
        self.last_release = self.last_pressure = -100

    def release(self, tick, dy):
        if tick - self.last_release < 6 or abs(dy) < .25:
            return
        self.left = .96 * self.left + (dy < 0)
        self.right = .96 * self.right + (dy > 0)
        self.last_release = tick

    def pressure(self, tick, distance):
        if tick - self.last_pressure < 8:
            return
        self.press = .95 * self.press + (distance < 5)
        self.space = .95 * self.space + (distance >= 5)
        self.last_pressure = tick

    @property
    def lateral(self):
        return (self.right - self.left) / (self.right + self.left)

    @property
    def urgency(self):
        return self.press / (self.press + self.space)


class Player:
    def __init__(self, side, team):
        self.side = 1 if side == "l" else -1
        self.letter, self.team = side, team
        self.model = Tendencies()
        self.rival_speed = .85
        self.stamina = 8000.0
        self.effort = 1.0
        self.speed_samples = 0
        self.outcomes = {}
        self.evaluated = 0
        self.mode = "before_kick_off"
        self.start_x = -2 if side=="l" else -11
        self.reset()

    def reset(self):
        self.pos, self.rot = complex(self.start_x,0), 1+0j
        self.ball = self.rival = None
        self.bt = self.rt = self.pt = -100
        self.velocity = 0j
        self.rival_velocity = 0j
        self.body_speed = 0j
        self.observed_motion = None
        self.pending = None
        self.kicked = -100
        self.restart_pending = False
        self.control_start=None
        self.contact_tick=-100
        self.receive_since = None
        self.await_release = False

    def referee(self, mode):
        if mode.startswith("goal_") and re.fullmatch(r"goal_[lr]_\d+", mode):
            self.mode = "before_kick_off"
            self.start_x = -11 if mode.split("_")[1] == self.letter else -2
            self.reset()
            return f"(move {self.start_x} 0)"
        if mode.startswith("kick_off_"):
            self.await_release = mode != "kick_off_"+self.letter
            self.receive_since = None
        if mode != "play_on":
            self.pending = None
            self.restart_pending = False
        self.mode = mode
        if mode == "before_kick_off":
            self.reset()
            return f"(move {self.start_x} 0)"

    def run_to(self, target, power=100):
        direction = angle((target-self.pos) / self.rot)
        if abs(direction) > 12:
            return f"(turn {limit(direction * (1+4*abs(self.body_speed)), -180, 180):.1f})"
        return f"(dash {power})"

    def feedback(self, tick, ball, rival):
        """Credit the last open-play touch once its short-term result is visible."""
        if self.pending is None:
            return
        start, origin, key = self.pending
        age = tick-start
        if age < 3:
            return
        lost = rival is not None and abs(rival-ball) < 1.3 and abs(self.pos-ball) > 2
        recovered = abs(self.pos-ball) < 1.05
        if not (lost or recovered or age >= 18):
            return
        reward = limit((ball.real-origin.real)/9 + .8*recovered - 1.8*lost,-2,2)
        total, count = self.outcomes.get(key,(0,0))
        self.outcomes[key] = (.94*total+reward,.94*count+1)
        self.evaluated += 1
        self.pending = None

    def action_key(self, ball, rival, power, heading):
        pressured = rival is not None and abs(rival-ball) < 8
        offset = angle(cmath.rect(1,heading)/(52.5-ball or 1))
        lane = -1 if offset < -12 else 1 if offset > 12 else 0
        return (ball.real > 8, pressured, power >= 60, lane)

    def kick_plan(self, ball, rival, power, heading, rate):
        """Predict decaying ball flight and compare rival arrival along its path."""
        impulse = cmath.rect(power*rate, heading)
        velocity = self.velocity + impulse
        if abs(velocity) > 3:
            velocity *= 3 / abs(velocity)
        point = ball
        margin = 40
        first = None
        # Evaluate every second cycle. A shot is only a shot if it crosses the line.
        for t in range(2, 51, 2):
            last = point
            point = point + 1.94*velocity
            velocity *= .94**2
            if rival is not None:
                drift = self.rival_velocity * min(2, t)
                gap = abs(point-rival-drift) - self.rival_speed * max(0,t-2) - 1
                margin = min(margin,gap)
            if point.real > 52.5 and last.real <= 52.5:
                y = last.imag+(point.imag-last.imag)*(52.5-last.real)/(point.real-last.real)
                if abs(y) < 6:
                    return 100 + min(10, margin)*2 - .3*t - .8*abs(y)
                return -80
            if abs(point.imag) > 32 or point.real < -51:
                return -70 if first is None else first
            if first is None and t >= 4 and abs(point-self.pos) <= .93*t-1:
                first = (1.4*(point.real-ball.real) - .20*abs(point.imag)
                         + 2*limit(margin,-12,8) - .28*t)
                if rival is not None and point.real > rival.real+1:
                    first += 7
        return first if first is not None else -45 + .25*(point.real-ball.real)

    def with_ball(self, tick, ball, rival):
        if rival is not None:
            self.model.pressure(tick,abs(ball-rival))
        rel = (ball-self.pos)/self.rot
        rate = .027*(1-.25*abs(angle(rel))/180-.25*limit((abs(rel)-.385)/.7,0,1))
        best = (-math.inf, 0, 0)
        goal = 52.5+0j
        for y in (-5,-3,0,3,5):
            aim = goal + y*1j - ball
            desired = 2.9*aim/max(.01,abs(aim)) - self.velocity
            heading = cmath.phase(desired)
            score = self.kick_plan(ball,rival,100,heading,rate)
            best = max(best, (score,100,heading))
        forward = cmath.phase(goal-ball)
        for offset in (-55,-32,-16,0,16,32,55):
            for power in (28,45,65,90):
                heading = forward + offset*DEG
                score = self.kick_plan(ball,rival,power,heading,rate)
                key = self.action_key(ball,rival,power,heading)
                total,count = self.outcomes.get(key,(0,0))
                score += 3 * total/(count+2)
                if self.mode != "play_on":
                    # Seek territory from a restart, as a second touch must wait.
                    score += .55*power
                best = max(best,(score,power,heading))
        _,power,heading = best
        if self.mode == "play_on":
            self.pending = (tick,ball,self.action_key(ball,rival,power,heading))
        self.kicked = tick
        if self.mode != "play_on":
            self.restart_pending = True
        direction = angle(cmath.rect(1,heading)/self.rot)
        return f"(kick {power} {direction:.2f})"

    def see(self, tick, objects):
        fit = locate(objects, self.side)
        if not fit:
            elapsed = min(2, max(0, tick - getattr(self, "last_sense_tick", tick)))
            self.pos += self.body_speed * self.rot * elapsed
        self.last_sense_tick = tick
        if fit:
            self.pos, self.rot = fit
            self.pt = tick
        else:
            # Even a single flag corrects heading while the last position is fresh.
            landmarks = [(abs(v), v, self.side * FLAGS[k]) for k,v in objects.items()
                         if k in FLAGS and abs(v) > 1]
            if landmarks:
                _, v, p = min(landmarks, key=lambda item: item[0])
                d = (p-self.pos)/v
                if abs(d) > .01:
                    self.rot = d/abs(d)
        rel = objects.get("b")
        rivals = [v for k,v in objects.items() if (k == "p" or k.startswith("p "))
                  and not k.startswith(f'p "{self.team}"')]
        other = min(rivals, key=abs) if rivals else None
        previous_rival, previous_rt = self.rival, self.rt
        if other is not None:
            self.rival, self.rt = self.pos + self.rot*other, tick
            dt_r = tick-previous_rt
            if fit and previous_rival is not None and 0 < dt_r <= 4:
                v = (self.rival-previous_rival)/dt_r
                if abs(v) <= 1.6:
                    self.rival_velocity = .5*self.rival_velocity + .5*v
                    if abs(v) > .45:
                        self.rival_speed = limit(.95*self.rival_speed+.05*abs(v),.65,1.2)
                        self.speed_samples += 1
        doppler = getattr(self,"observed_rival_motion",None)
        if other is not None and doppler is not None and fit:
            measured = (doppler+self.body_speed)*self.rot
            if abs(measured)<1.35:
                self.rival_velocity = .7*measured+.3*self.rival_velocity
        age = tick-self.rt
        rival = self.rival+self.rival_velocity*min(age,3) if age <= 12 and self.rival is not None else None
        if self.mode == "before_kick_off":
            return None
        if self.mode != "play_on":
            if self.mode == "drop_ball":
                return None
            if not self.mode.endswith("_"+self.letter):
                # Defend a dead ball on the line between its position and our goal.
                if self.mode.startswith(("kick_off","corner_kick","kick_in","free_kick","goal_kick","indirect_free_kick")):
                    if rel is None:
                        return "(turn 105)"
                    spot = self.pos + self.rot*rel
                    line = -52.5-spot
                    block = spot + 22*line/max(.1,abs(line))
                    block = complex(limit(block.real,-50,-.8 if self.mode.startswith("kick_off") else 50),
                                    limit(block.imag,-32,32))
                    if abs(block-self.pos) > 1.5:
                        return self.run_to(block)
                    if abs(angle(rel)) > 12:
                        return f"(turn {angle(rel):.1f})"
                return None
        if rel is None:
            if self.ball is not None and tick-self.bt <= 16 and abs(self.ball-self.pos) > 1:
                predicted = self.ball+self.velocity*((1-.94**(tick-self.bt))/.06)
                bearing = angle((predicted-self.pos)/self.rot)
                if abs(bearing) > 12:
                    return f"(turn {bearing:.1f})"
            return "(turn 105)"
        ball = self.pos + self.rot*rel
        dt = tick-self.bt
        old_ball = self.ball
        old_velocity = self.velocity
        velocity = 0j
        if self.ball is not None and 0 < dt <= 4 and fit:
            estimate = (ball-self.ball)/dt
            if abs(estimate) <= 3.4:
                velocity = .7*estimate + .3*self.velocity
                if (self.mode == "play_on" and tick-self.kicked > 5 and
                    previous_rival is not None and self.bt-previous_rt in range(3)
                    and abs(previous_rival-self.ball) < 2 and abs(estimate) > .8
                    and abs(estimate-self.velocity) > .55):
                    self.model.release(tick, estimate.imag)
        if self.observed_motion is not None:
            measured = (self.body_speed + self.observed_motion)*self.rot
            if abs(measured) < 3.4:
                velocity = .8*measured + .2*velocity
        if (self.mode == "play_on" and old_ball is not None and 0 < dt <= 3
                and previous_rival is not None and self.bt-previous_rt in range(3)
                and abs(previous_rival-old_ball)<2.1 and abs(old_ball-self.pos)>2
                and tick-self.kicked>5 and tick-self.last_observed_release>7
                and abs(velocity-old_velocity*.94**dt)>.6 and abs(velocity)>.85):
            self.examples.append((self.situation(old_ball),velocity/abs(velocity)))
            self.examples = self.examples[-70:]
            context = self.release_context(old_ball)
            toward_goal = (-52.5-old_ball)/max(.01,abs(-52.5-old_ball))
            observed = velocity / abs(velocity) / toward_goal
            old,count = self.release_models.get(context,(0j,0.))
            self.release_models[context] = (.93*old+observed,.93*count+1)
            self.last_observed_release=tick
        self.ball, self.bt, self.velocity = ball, tick, velocity
        if self.mode == "play_on":
            self.feedback(tick, ball, rival)
        if self.restart_pending and self.mode == "play_on":
            # Wait for another touch after our restart. Approach the passing lane.
            touched = (rival is not None and abs(rival-ball) < 1.1
                       and tick-self.kicked > 2)
            changed_course = (tick-self.kicked > 5 and 0 < dt <= 3
                              and self.observed_motion is not None
                              and abs(velocity-old_velocity*.94**dt) > .8)
            if touched or changed_course:
                self.restart_pending = False
            elif tick-self.kicked > 1:
                reach = limit(4+abs(ball-self.pos)*.16,5,11)
                if rival is not None:
                    their_time,receive=self.race(rival,self.rival_velocity,ball,velocity,self.rival_speed,.5)
                    if their_time<39:
                        ball=receive
                support = ball + min(21, max(6,abs(ball+52.5)*.30))*self.passing_lane(ball)
                if abs(support-self.pos) < 1.4:
                    return f"(turn {angle(rel):.1f})" if abs(angle(rel))>10 else None
                return self.run_to(support)
        if abs(rel) <= .93:
            if tick-self.pt > 6:
                goal_name = "g r" if self.side == 1 else "g l"
                if goal_name in objects:
                    return f"(kick 100 {angle(objects[goal_name]):.1f})"
            return self.with_ball(tick, ball, rival)
        if tick-self.pt > 6:
            return f"(turn {angle(rel):.1f})" if abs(angle(rel)) > 12 else "(dash 95)"
        target = ball
        for steps in range(1,45):
            target = ball + velocity * ((1-.94**steps)/.06)
            target = complex(limit(target.real,-52,52),limit(target.imag,-33.7,33.7))
            turn_cost = abs(angle((target-self.pos)/self.rot))/80
            if abs(target-self.pos) <= max(0,steps-turn_cost)*.95+.65:
                break
        if (rival is not None and abs(rival-ball) < 2.4 and abs(rel) > 5
                and self.pos.real < ball.real and velocity.real > -1):
            # Block the line to goal, shifted toward the rival's observed exit side.
            goalward = (-52.5-ball) / max(.1, abs(-52.5-ball))
            total,count=self.delay_model[ball.real>0]
            delay=total/count
            distance=limit(3.6-delay,.6,3.0)
            target = ball + distance*self.passing_lane(ball)
        if abs(rel)>1.15 and self.mode=="play_on":
            aim = (52.5-target)/max(.01,abs(52.5-target))
            target -= .48*aim
        if self.mode == "play_on" and abs(rel) < 12 and (rival is None or abs(rival-ball)>1.3 or abs(rel)<4):
            return self.pursuit(ball,velocity,target)
        return self.run_to(target)


def play(args):
    address = (socket.gethostbyname(args.host), args.port)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(5)
        sock.sendto(f"(init {args.team} (version 19))\0".encode(), address)
        data, peer = sock.recvfrom(65535)
        match = re.fullmatch(r"\(init ([lr]) (\d+) (\w+)\)", data.rstrip(b"\0").decode())
        if not match:
            raise RuntimeError("Servidor respondeu: "+data.decode(errors="replace"))
        player = Miranha(match[1], args.team)
        player.mode = match[3]
        sock.connect(peer)
        def send(command):
            if command:
                sock.send((command+"\0").encode())
        send("(gaussian_see)")
        send("(change_view narrow high)")
        if player.mode == "before_kick_off":
            send(f"(move {player.start_x} 0)")
        print(f"{args.team} conectado | lado {match[1]} | camisa {match[2]}", flush=True)
        try:
            while True:
                msg = sock.recv(65535).rstrip(b"\0").decode()
                if msg.startswith("(server_param "):
                    decay = re.search(r"\(ball_decay ([0-9.]+)\)",msg)
                    if decay and 0<float(decay[1])<1:
                        player.ball_decay=float(decay[1])
                elif msg.startswith("(see "):
                    tick = int(msg.split()[1].rstrip(")"))
                    objects = observations(msg)
                    rates = re.search(r"\(\(b\) [^ ()]+ [^ ()]+ ([-+.0-9eE]+) ([-+.0-9eE]+)",msg)
                    player.observed_motion = None
                    if rates and abs(objects.get("b",0)) > .01:
                        rel = objects["b"]
                        radial = float(rates[1])
                        tangent = float(rates[2])*DEG*abs(rel)
                        player.observed_motion = rel/abs(rel)*complex(radial,tangent)
                    player.observed_rival_motion = None
                    player.observed_facing = None
                    for name, fields in OBJECT.findall(msg):
                        tokens=fields.split()
                        if name.startswith("p ") and len(tokens)>=6 and not name.startswith(f'p "{args.team}"'):
                            try:
                                player.observed_facing = float(tokens[4])*DEG
                                ray = objects.get(name,0j)
                                if abs(ray)>.05:
                                    radial, angular = map(float,tokens[2:4])
                                    player.observed_rival_motion = ray/abs(ray)*complex(radial,angular*DEG*abs(ray))
                            except ValueError:
                                pass
                            break
                    action = player.see(tick, objects)
                    send(player.budget(action,tick))
                    player.after_command(action,tick)
                elif msg.startswith("(sense_body "):
                    energy = re.search(r"\(stamina ([^ ()]+) ([^ ()]+)",msg)
                    if energy:
                        player.stamina=float(energy[1])
                        player.effort=float(energy[2])
                    motion = re.search(r"\(speed ([^ ()]+) ([^ ()]+)\)",msg)
                    if motion:
                        player.body_speed = cmath.rect(float(motion[1]),float(motion[2])*DEG)
                elif msg.startswith("(hear "):
                    parts = msg.strip("()").split()
                    if len(parts) == 4 and parts[2] == "referee":
                        if parts[3] == "time_over":
                            break
                        send(player.referee(parts[3]))
                elif msg == "(think)":
                    send("(done)")
        finally:
            print(f"Viés lateral {player.model.lateral:+.2f} | "
                  f"pressão estimada {player.model.urgency:.0%} | "
                  f"amostras de corrida {player.speed_samples} | jogadas avaliadas {player.evaluated} | "
                  f"saídas rivais memorizadas {len(player.examples)} | previsões avaliadas {player.forecasts_scored}", flush=True)
            try:
                send("(bye)")
            except OSError:
                pass



class Orion(Player):
    def __init__(self, side, team):
        super().__init__(side, team)
        self.errors = [0.7, 0.7, 0.7]
        self.forecast = None
        self.forecasts_scored = 0
        self.opening_value = [0.0,0.0,0.0]
        self.opening_count = [0,0,0]
        self.active_opening = None
        self.last_facing = None
        self.observed_facing = None
        self.release_models = {}
        self.examples = []
        self.delay_model={True:(6.,3.), False:(6.,3.)}
        self.kickoff_speeds=[]
        self.open_samples = []
        self.open_seen = False
        self.last_observed_release = -100

    def reset(self):
        super().reset()
        self.forecast = None

    def hypotheses(self, rival, ball):
        toward = ball - rival
        pursuit = self.rival_speed * toward / max(0.1, abs(toward))
        guard = ball + 4 * (52.5-ball) / max(.1, abs(52.5-ball))
        block = guard-rival
        return self.rival_velocity, pursuit, self.rival_speed*block/max(1, abs(block))

    def predicted_motion(self, rival, ball):
        weights = [math.exp(-3*error) for error in self.errors]
        velocities = self.hypotheses(rival, ball)
        estimate=sum(w*v for w,v in zip(weights, velocities))/sum(weights)
        if self.last_facing and abs(self.rt-self.last_facing[0])<3:
            heading=self.last_facing[1]
            estimate=.78*estimate+.22*abs(estimate)*heading
        return estimate

    def see(self, tick, objects):
        fit = locate(objects, self.side)
        opponents = [v for k,v in objects.items() if (k == "p" or k.startswith("p "))
                     and not k.startswith(f'p "{self.team}"')]
        if fit and opponents and "b" in objects and self.mode == "play_on":
            pos, rot = fit
            if self.observed_facing is not None:
                self.last_facing = tick, rot*cmath.rect(1,self.observed_facing)
            rival = pos + rot*min(opponents,key=abs)
            if self.forecast:
                last, origin, guesses = self.forecast
                dt = tick-last
                if 0 < dt <= 4:
                    observed = (rival-origin)/dt
                    if abs(observed) < 1.65:
                        for i, guess in enumerate(guesses):
                            self.errors[i] = .93*self.errors[i] + .07*abs(guess-observed)
                        self.forecasts_scored += 1
            self.forecast = tick, rival, self.hypotheses(rival,pos+rot*objects["b"])
        else:
            self.forecast = None
        rel = objects.get("b")
        command = super().see(tick, objects)
        if (rel is not None and self.mode == "play_on" and not self.restart_pending
                and .93 < abs(rel) <= 1.075 and tick-self.pt <= 5):
            rival = self.rival if tick-self.rt <= 10 else None
            return self.with_ball(tick,self.ball,rival)
        if self.await_release and self.mode == "play_on":
            self.await_release = False
            self.receive_since = tick
            self.open_seen = False
        if (self.receive_since is not None and not self.open_seen and self.ball is not None
                and rel is not None and 1 <= tick-self.receive_since <= 7 and self.velocity.real < -.25):
            self.open_samples.append(limit(self.velocity.imag / -self.velocity.real,-1,1))
            self.kickoff_speeds.append(abs(self.velocity))
            self.kickoff_speeds=self.kickoff_speeds[-7:]
            self.open_samples = self.open_samples[-7:]
            self.open_seen = True
        if (self.receive_since is not None and self.mode=="play_on" and rel is not None
                and 0 <= tick-self.receive_since <= 12 and abs(rel)>1.05
                and self.velocity.real<-.6 and self.ball.real>self.pos.real+1.2):
            # Cut across the flight of the restart without turning away from the ball.
            fraction = (self.pos.real-self.ball.real)/self.velocity.real
            if 0<fraction<16:
                crossing = self.ball+self.velocity*fraction
                destination=self.ball+self.velocity*min(fraction,3.2)
                return self.run_to(destination)
        if self.mode == "kick_off_"+("r" if self.letter=="l" else "l"):
            if rel is None:
                return "(turn 65)"
            # Wait outside the centre circle, facing the kicker to see the release.
            if self.open_samples and abs(self.pos.real) > 9.5:
                ordered=sorted(self.open_samples)
                slope=ordered[len(ordered)//2]
                target_y=limit(-self.pos.real*slope,-5,5)
                depth=-limit(8+4*sorted(self.kickoff_speeds)[len(self.kickoff_speeds)//2],10,19)
                if abs(depth-self.pos.real)>1.3 and self.pos.real < -9.5:
                    return self.run_to(complex(depth,target_y),60)
                if abs(target_y-self.pos.imag)>.6:
                    return self.run_to(complex(self.pos.real,target_y),55)
            if abs(angle(rel)) > 9:
                return f"(turn {angle(rel):.2f})"
            if self.pos.real > -10:
                return "(dash -75)"
            return None
        if self.active_opening is not None and self.ball is not None:
            _,start = self.active_opening
            if tick-start>=40:
                pressure = 0 if self.rival is None else limit((abs(self.rival-self.ball)-abs(self.pos-self.ball))/12,-1,1)
                self.finish_opening(limit(.016*self.ball.real+.6*pressure,-1,1))
        # Learn the interval between the rival gaining control and releasing the ball.
        if self.mode=="play_on" and self.ball is not None and rel is not None:
            contact=self.rival is not None and tick-self.rt<=2 and abs(self.rival-self.ball)<1.6
            if contact and (self.control_start is None or tick-self.contact_tick>2):
                self.control_start=tick
                self.control_context=self.ball.real>0
            if contact:
                self.contact_tick=tick
            if self.control_start is not None and self.last_observed_release==tick:
                duration=tick-self.control_start
                if 0<duration<18:
                    total,count=self.delay_model[self.control_context]
                    self.delay_model[self.control_context]=(.9*total+duration,.9*count+1)
                self.control_start=None
            if tick-self.contact_tick>4:
                self.control_start=None
        if (self.mode=="play_on" and not self.restart_pending and rel is not None and
                self.rival is not None and tick-self.rt<3 and abs(self.rival-self.ball)<1.7
                and 1.09<abs(rel)<1.93 and abs(angle(rel))<24 and self.pos.real<self.ball.real):
            goal=angle((52.5-self.ball)/self.rot)
            if abs(goal)<55 and abs(rel.imag)<.42:
                return f"(tackle {goal:.1f} false)"
        return command

    def run_to(self, target, power=100):
        rel = (target-self.pos)/self.rot
        correction = rel - 1.35*self.body_speed
        direction = angle(correction)
        if abs(direction)<58 or abs(rel)<6:
            return f"(dash {min(power,max(25,abs(correction)*175)):.1f} {direction:.1f})"
        if abs(direction)>150 and abs(rel)<7:
            return f"(dash {-min(95,power)})"
        return f"(turn {limit(direction*(1+5*abs(self.body_speed)),-180,180):.1f})"

    def with_ball(self, tick, ball, rival):
        if self.mode.startswith("kick_off_"):
            return self.opening(tick,ball)
        if self.mode!="play_on" and abs(52.5-ball)>36:
            self.kicked=tick
            self.restart_pending=True
            return self.escape(tick,ball,rival,True)
        if rival is None and self.rival is not None and tick-self.rt<=48:
            toward=ball-self.rival
            rival=self.rival+toward/max(.1,abs(toward))*min(.88*(tick-self.rt),max(0,abs(toward)-4))
        if self.mode == "play_on":
            planned = self.plan_touch(tick,ball,rival)
            if planned:
                return planned
        if self.mode=="play_on" and (rival is None or abs(rival-ball)>5) and ball.real<25:
            return self.carry(tick,ball,rival)
        if self.mode=="play_on" and ball.real<8:
            return self.escape(tick,ball,rival,False)
        forward = (52.5-ball)/max(.01,abs(52.5-ball))
        incoming = (self.velocity/forward).real
        if self.mode == "play_on" and incoming < -.35 and (rival is None or abs(rival-ball)>3.5):
            rel = (ball-self.pos)/self.rot
            rate = .027*(1-.25*abs(angle(rel))/180-.25*limit((abs(rel)-.385)/.7,0,1))
            # Put the second touch within kicking distance on the goal side.
            placement = self.pos + self.body_speed*self.rot + .70*forward
            impulse = placement-ball-self.velocity
            power = min(100,abs(impulse)/rate)
            self.kicked = tick
            return f"(kick {power:.2f} {angle(impulse/self.rot):.2f})"
        return super().with_ball(tick,ball,rival)

    def carry(self,tick,ball,rival):
        # Choose the longest reachable self-pass with a head start at the next touch.
        rel=(ball-self.pos)/self.rot
        accel=2.7*(1-.25*abs(angle(rel))/180-.25*limit((abs(rel)-.385)/.7,0,1))
        toward=(52.5-ball)/max(.01,abs(52.5-ball))
        best=None
        for theta in (-48,-32,-17,0,17,32,48):
            lane=toward*cmath.rect(1,theta*DEG)
            for t in (4,7,11,16,22):
                head_start=self.pos + self.body_speed*self.rot
                reach=max(1,(t-1.5-abs(angle(lane/self.rot))/100)*.94)
                meet=head_start+reach*lane
                if abs(meet.imag)>31:
                    continue
                v=(meet-ball)*(.06/(1-.94**t))
                impulse=v-self.velocity
                if abs(impulse)>accel:
                    continue
                margin=12
                if rival is not None:
                    for k in range(1,t+1,2):
                        bp=ball+v*((1-.94**k)/.06)
                        gap=abs(bp-rival-self.rival_velocity*min(k,2))-.95*max(0,k-1)-1
                        margin=min(margin,gap)
                score=1.1*(meet.real-ball.real)-.18*abs(meet.imag)+3*min(4,margin)-.18*t
                if best is None or score>best[0]:
                    best=score,impulse
        if best is None:
            return self.escape(tick,ball,rival,False)
        self.kicked=tick
        return f"(kick {100*abs(best[1])/accel:.2f} {angle(best[1]/self.rot):.2f})"

    def escape(self,tick,ball,rival,restart):
        # Compare long outlets by progress, interception time and where the race ends.
        forward=(52.5-ball)/max(.01,abs(52.5-ball))
        rel=(ball-self.pos)/self.rot
        accel=2.7*(1-.25*abs(angle(rel))/180-.25*limit((abs(rel)-.385)/.7,0,1))
        motion=self.predicted_motion(rival,ball) if rival is not None else 0j
        best=(-math.inf,0,0)
        for offset in (-59,-40,-27,-16,-7,0,7,16,27,40,59):
            lane=forward*cmath.rect(1,offset*DEG)
            for speed in ((2.9,) if restart else (1.1,1.65,2.2,2.9)):
                impulse=speed*lane-self.velocity
                scale=min(1,accel/max(.01,abs(impulse)))
                v=self.velocity+scale*impulse
                ours=other=50
                capture=ball
                for t in range(2,43,2):
                    p=ball+v*((1-.94**t)/.06)
                    if abs(p.imag)>33.3 or abs(p.real)>52:
                        break
                    if rival is not None and other==50 and abs(p-rival-motion*min(2,t))<1.05+.94*max(0,t-1):
                        other=t
                    if ours==50 and abs(p-self.pos-self.body_speed*self.rot)<.95+.97*max(0,t-1.2-abs(angle(lane/self.rot))/135):
                        ours=t
                        capture=p
                    if ours!=50 and other!=50:
                        break
                score=1.7*(capture.real-ball.real)+3.6*limit(other-ours,-14,9)-.27*ours-.23*abs(capture.imag)
                if restart:
                    score+=.75*(p.real-ball.real)
                best=max(best,(score,scale*abs(impulse)/accel*100,angle(impulse/self.rot)))
        self.kicked=tick
        return f"(kick {best[1]:.2f} {best[2]:.2f})"

    def finish_opening(self,reward):
        if self.active_opening is None:
            return
        arm,_ = self.active_opening
        self.opening_value[arm] = .8*self.opening_value[arm]+reward
        self.opening_count[arm] = .8*self.opening_count[arm]+1
        self.active_opening = None

    def referee(self,mode):
        if re.fullmatch(r"goal_[lr]_\d+",mode):
            self.finish_opening(1 if mode.split("_")[1]==self.letter else -1)
        return super().referee(mode)

    def opening(self,tick,ball):
        # Compare three legal restarts. Shrink rare observations toward a prior.
        prior = (.3,.04,0)
        utility=[(v+2*p)/(count+2)+.10/math.sqrt(count+1)
                 for v,p,count in zip(self.opening_value,prior,self.opening_count)]
        arm=max(range(3),key=utility.__getitem__)
        power,offset=((85,10),(85,-10),(32,0))[arm]
        self.kicked=tick
        self.restart_pending=True
        self.active_opening=arm,tick
        aim=(52.5-ball)*cmath.rect(1,offset*DEG)
        return f"(kick {power} {angle(aim/self.rot):.2f})"

    def pursuit(self,ball,velocity,target):
        """Simulate the first body command, then pursue the decaying ball."""
        rel=(ball-self.pos)/self.rot
        travel=velocity/self.rot
        direct=angle((target-self.pos)/self.rot-self.body_speed)
        choices=[("turn",limit(direct*(1+5*abs(self.body_speed)),-180,180)),
                 ("dash",0),("dash",direct),("dash",angle(rel)),
                 ("dash",limit(direct,-35,35)),("wait",0)]
        best_value=math.inf
        selected=None
        for action,amount in choices:
            pos=0j
            speed=self.body_speed
            rot=1+0j
            future=rel
            drift=travel
            value=100
            for t in range(1,14):
                if t==1:
                    kind,direction=action,amount
                else:
                    waypoint=future+drift*min(4,abs(future-pos)) - pos-speed
                    direction=angle(waypoint/rot)
                    if abs(direction)>55 and abs(waypoint)>2:
                        kind="turn"
                        direction=limit(direction*(1+5*abs(speed)),-180,180)
                    else:
                        kind="dash"
                if kind=="turn":
                    rot*=cmath.rect(1,direction*DEG/(1+5*abs(speed)))
                elif kind=="dash":
                    theta=abs(direction)
                    rate=(1-.6*theta/90) if theta<90 else (.4+.3*(theta-90)/90)
                    speed+=.6*rate*rot*cmath.rect(1,direction*DEG)
                    if abs(speed)>1.05:
                        speed*=1.05/abs(speed)
                pos+=speed
                speed*=.4
                future+=drift
                drift*=.94
                delta=future-pos
                dist=abs(delta)
                value=min(value,t+1.9*max(0,dist-1)+.0015*abs(angle(delta/rot)))
                if dist<=1.02:
                    value=t+.24*abs(dist-.65)+.002*abs(angle(delta/rot))
                    break
            if value<best_value:
                best_value=value
                if action=="dash":
                    selected=f"(dash 100 {amount:.1f})"
                elif action=="turn":
                    selected=f"(turn {amount:.1f})"
                else:
                    selected=None
        return selected

    def budget(self,action,tick):
        """Price dash energy according to reserves and proximity of a duel."""
        if not action or not action.startswith("(dash "):
            return action
        tokens=action.strip("()").split()
        power=float(tokens[1])
        distance=abs(self.ball-self.pos) if self.ball is not None else 30
        contest=self.rival is not None and tick-self.rt<8 and abs(self.rival-self.pos)<9
        cost=abs(power)*(2 if power<0 else 1)
        reserve=2800
        # A reserve is useful only if it can be spent on a race for the ball.
        own=abs(self.pos-self.ball) if self.ball is not None else 100
        opp=abs(self.rival-self.ball) if self.rival is not None and self.ball is not None and tick-self.rt<10 else 100
        capacity=47+53*limit((self.stamina-reserve)/2300,0,1)
        if self.mode=="play_on" and own<16 and abs(own-opp)<9 and self.stamina>reserve-200:
            capacity=100
        if self.restart_pending and self.stamina<6500 and own<9:
            capacity=min(capacity,55)
        if self.stamina<reserve-250:
            capacity=min(capacity,42)
        if cost<=capacity:
            return action
        tokens[1]=f"{power*capacity/cost:.2f}"
        return "("+ " ".join(tokens)+")"

    def release_context(self,ball):
        # Near/far goal and the side of pressure distinguish clearances from shots.
        pressure = (self.pos-ball)/(-52.5-ball or 1)
        return (ball.real>0, pressure.imag>0)

    def situation(self,ball):
        relative = (self.pos-ball)/max(3,abs(self.pos-ball))
        return (ball.real/48,ball.imag/28,relative.real,relative.imag)

    def passing_lane(self,ball):
        direct=(-52.5-ball)/max(.01,abs(-52.5-ball))
        vector,count=self.release_models.get(self.release_context(ball),(0j,0))
        prior=direct*(2+vector)/max(.1,abs(2+vector))
        now=self.situation(ball)
        prediction=2*prior
        neighbors=sorted(((sum((a-b)**2 for a,b in zip(now,features)),index,direction)
                          for index,(features,direction) in enumerate(self.examples)),
                         key=lambda item:item[0])[:6]
        for distance,index,direction in neighbors:
            weight=math.exp(-2*distance-.015*(len(self.examples)-1-index))
            prediction+=weight*direction
        return prediction/max(.1,abs(prediction))

    def setup_shot(self, tick, ball, rival):
        """Plan a controllable first touch and a shot one cycle later."""
        if self.mode!="play_on" or self.kicked==tick-1 or not 12<abs(52.5-ball)<50:
            return None
        if rival is not None and abs(rival-ball)<2.7:
            return None
        goal=52.5+0j
        first=self.kick_capacity(ball-self.pos)
        next_pos=self.pos+self.rot*self.body_speed
        first_best=None
        for lead in (.48,.76,.98):
            for lateral in (-.30,0,.30):
                bearing=(goal-ball)/max(.01,abs(goal-ball))
                offset=lead*bearing + 1j*lateral*bearing
                place=next_pos+offset
                initial_v=place-ball
                push=initial_v-self.velocity
                if abs(push)>first or abs(initial_v)>3 or abs(offset)>1.03:
                    continue
                follow_capacity=self.kick_capacity(offset)
                for y in (-4,0,4):
                    course=complex(52.5,y)-place
                    lane=course/abs(course)
                    moving=.94*initial_v/lane
                    if abs(moving.imag)>=follow_capacity:
                        continue
                    speed=min(3,moving.real+math.sqrt(follow_capacity**2-moving.imag**2))
                    if speed<=abs(course)*.06+.13:
                        continue
                    duration=math.log1p(-.06*abs(course)/speed)/math.log(.94)
                    margin=10
                    if rival is not None:
                        # Evaluate the tightest point of the defender's race.
                        for t in range(1,math.ceil(duration),2):
                            p=place+lane*speed*((1-.94**t)/.06)
                            gap=abs(p-rival-self.rival_velocity*min(2,t))-1-self.rival_speed*t
                            margin=min(margin,gap)
                    value=min(margin,8)-.20*duration-.13*abs(y)
                    if margin>-1 and (first_best is None or value>first_best[0]):
                        first_best=(value,push)
        if first_best:
            push=first_best[1]
            self.kicked=tick
            return f"(kick {100*abs(push)/first:.2f} {angle(push/self.rot):.2f})"
        return None

    def kick_capacity(self,offset):
        return 2.7*(1-.25*abs(angle(offset/self.rot))/180-.25*limit((abs(offset)-.385)/.7,0,1))

    def plan_touch(self,tick,ball,rival):
        """Search physically feasible shot and transition trajectories."""
        relative = (ball-self.pos)/self.rot
        acceleration = 2.7*(1-.25*abs(angle(relative))/180-.25*limit((abs(relative)-.385)/.7,0,1))
        goal = 52.5+0j
        motion = self.predicted_motion(rival,ball) if rival is not None else 0j
        candidates = []
        # Cancel lateral ball velocity before applying the remaining kick impulse.
        for y in (-6,-4.5,-2,0,2,4.5,6):
            target=goal+y*1j
            lane=(target-ball)/max(.01,abs(target-ball))
            current=self.velocity/lane
            if abs(current.imag)>=acceleration:
                continue
            aligned=math.sqrt(acceleration**2-current.imag**2)
            speed=min(3,current.real+aligned)
            if speed<=.06*abs(target-ball)+.05:
                continue
            gap=20
            if rival is not None:
                for t in range(1,50):
                    travel=speed*(1-.94**t)/.06
                    if travel>=abs(target-ball):
                        break
                    point=ball+travel*lane
                    gap=min(gap,abs(point-rival-motion*min(t,3))-1-max(0,t-2)*self.rival_speed)
            score=min(9,gap)-.11*abs(y)+.55*speed
            candidates.append((score,lane*complex(aligned,-current.imag)))
        if candidates:
            score,impulse=max(candidates,key=lambda c:c[0])
            if score>-.5 or abs(goal-ball)<20:
                self.kicked=tick
                return f"(kick 100 {angle(impulse/self.rot):.2f})"
        setup=self.setup_shot(tick,ball,rival)
        if setup:
            return setup
        if (rival is None or abs(rival-ball)>4) and tick-self.kicked>1 and 23<abs(goal-ball)<44:
            lane=(goal-ball)/abs(goal-ball)
            # Set up a second kick with positive forward momentum.
            next_pos=self.pos+self.rot*self.body_speed
            impulse=next_pos+.85*lane-ball-self.velocity
            if abs(impulse)<=acceleration and (self.velocity/lane).real<.45:
                self.kicked=tick
                return f"(kick {100*abs(impulse)/acceleration:.1f} {angle(impulse/self.rot):.1f})"
        return None

    def kick_plan(self, ball, rival, power, heading, rate):
        value = super().kick_plan(ball,rival,power,heading,rate)
        if rival is None:
            return value
        motion = self.predicted_motion(rival,ball)
        velocity = self.velocity + cmath.rect(power*rate,heading)
        if abs(velocity) > 3:
            velocity *= 3/abs(velocity)
        point = ball
        margin = 20
        for t in range(1,13):
            point += velocity
            velocity *= .94
            predicted = rival + motion*min(4,t)
            margin = min(margin,abs(point-predicted)-max(0,t-4)*self.rival_speed)
            if point.real >= 52.5 or abs(point.imag)>34:
                break
        return value + 1.8*limit(margin-1,-6,4)



class Atlas(Orion):
    """Predict the next ball carrier and contest the best reachable point."""

    def __init__(self, side, team):
        super().__init__(side, team)
        self.movement_errors = {}
        self.last_prediction = None
        self.rival_predictions = 0

    def reset(self):
        super().reset()
        self.last_prediction = None

    def movement_key(self, rival, ball):
        return (abs(rival-ball) < 3, ball.real < 0)

    def trajectories(self, rival, ball):
        velocity = self.rival_velocity
        def heading(target):
            ray = target-rival
            return self.rival_speed*ray/max(.1,abs(ray))
        return (velocity, heading(ball), heading(ball+4*self.passing_lane(ball)),
                heading(ball+self.velocity*4), heading(-52.5+0j), 0j)

    def predicted_motion(self, rival, ball):
        estimates = self.trajectories(rival, ball)
        key = self.movement_key(rival, ball)
        errors = self.movement_errors.get(key, [0.6]*len(estimates))
        weights = [math.exp(-4*error) for error in errors]
        return sum(w*v for w,v in zip(weights, estimates))/sum(weights)

    def see(self, tick, objects):
        command = super().see(tick, objects)
        if self.mode != "play_on":
            self.last_prediction = None
        if self.mode == "play_on" and self.rt == tick and self.pt == tick and "b" in objects:
            if self.last_prediction:
                prev, pos, key, estimates = self.last_prediction
                dt = tick-prev
                actual = (self.rival-pos)/max(1,dt)
                if 1 <= dt <= 3 and abs(actual)<1.6:
                    errors = self.movement_errors.setdefault(key,[.6]*len(estimates))
                    for i, estimate in enumerate(estimates):
                        errors[i] = .89*errors[i]+.11*abs(estimate-actual)
                    self.rival_predictions += 1
            key = self.movement_key(self.rival,self.ball)
            self.last_prediction = tick,self.rival,key,self.trajectories(self.rival,self.ball)
        if ("b" not in objects or self.ball is None or tick-self.pt>3
                or self.mode!="play_on" or self.restart_pending or abs(objects["b"])<=1.1):
            return command
        if self.rival is None or tick-self.rt>6:
            return command
        ball,rival=self.ball,self.rival
        distance=abs(ball-self.pos)
        # Challenge a moving opponent at the anticipated release, protecting goal side.
        if abs(rival-ball)<3 and 3<distance<32 and self.pos.real<ball.real+2:
            motion=self.predicted_motion(rival,ball)
            lane=self.passing_lane(ball)
            delay_sum,weight=self.delay_model[ball.real>0]
            delay=limit(delay_sum/weight,1,4)
            danger=limit((22-ball.real)/40,0,1)
            block=ball+motion*min(delay,2)+lane*(1.1+2.5*danger)
            if abs(block-self.pos)>1.5:
                return self.run_to(block)
        return command

    def with_ball(self,tick,ball,rival):
        if self.mode != "play_on" or self.restart_pending:
            return super().with_ball(tick,ball,rival)
        shot=self.plan_touch(tick,ball,rival)
        if shot:
            return shot
        if ball.real < -24 and rival is not None and abs(rival-ball)<4:
            clearance=self.clearance(tick,ball,rival)
            if clearance:
                return clearance
        if rival is None or abs(rival-ball)>11:
            return self.carry(tick,ball,rival)
        # Roll the ball past the defender. Compare the time both players need
        # to reach each sample, including their initial heading and momentum.
        capacity=self.kick_capacity(ball-self.pos)
        axis=(52.5-ball)/max(.01,abs(52.5-ball))
        predicted=self.predicted_motion(rival,ball)
        best=None
        for delta in (-70,-48,-32,-18,-8,0,8,18,32,48,70):
            lane=axis*cmath.rect(1,delta*DEG)
            for speed in (1.05,1.55,2.05,2.55,3.0):
                push=speed*lane-self.velocity
                if abs(push)>capacity:
                    push*=capacity/abs(push)
                v=self.velocity+push
                first=other=40
                place=ball
                for t in range(1,34):
                    p=ball+v*((1-.94**t)/.06)
                    if abs(p.imag)>33 or abs(p.real)>52:
                        break
                    rel=(p-self.pos)/self.rot-self.body_speed
                    if first==40 and abs(rel)<1+max(0,t-1.4-abs(angle(rel))/120)*.98:
                        first,place=t,p
                    rp=p-rival-predicted*min(t,2)
                    if other==40 and abs(rp)<1.05+self.rival_speed*max(0,t-1):
                        other=t
                    if first<40 and other<40:
                        break
                margin=limit(other-first,-12,8)
                value=2.9*margin+.85*(place.real-ball.real)-.25*abs(place.imag)-.12*first
                if first==40:
                    value-=20
                if best is None or value>best[0]:
                    best=value,push
        if best and best[0]>-15:
            impulse=best[1]
            self.kicked=tick
            return f"(kick {100*abs(impulse)/capacity:.2f} {angle(impulse/self.rot):.2f})"
        return self.escape(tick,ball,rival,False)

    def opening(self,tick,ball):
        # Send the restart beyond the receiver's immediate tackling reach.
        arm = max(range(3), key=lambda i: (self.opening_value[i]+[.8,.65,.1][i])/
                  (self.opening_count[i]+1)+.18/math.sqrt(self.opening_count[i]+1))
        direction = (1 if self.rival is None or self.rival.imag<=0 else -1)
        offset = (28*direction,-28*direction,12*direction)[arm]
        self.active_opening=arm,tick
        self.kicked=tick
        self.restart_pending=True
        return f"(kick 100 {angle((52.5-ball)/self.rot)+offset:.2f})"

    def pursuit(self,ball,velocity,target):
        # For a loose ball calculate the earliest reachable crossing on its path.
        if abs(velocity)>.28:
            for t in range(1,31):
                point=ball+velocity*((1-.94**t)/.06)
                if abs(point.real)>52.3 or abs(point.imag)>33.8:
                    break
                displacement=point-self.pos-self.body_speed*self.rot
                delay=abs(angle(displacement/self.rot))/125
                if abs(displacement) <= .78+max(0,t-delay)*.98:
                    return self.run_to(point)
        return super().pursuit(ball,velocity,target)


class Sentinela(Atlas):
    """Field player that estimates shot danger with a decaying-ball race."""
    guard_depth = 0.82
    opening_angle = 45
    opening_power = 100
    safety_margin = -1

    def clearance(self,tick,ball,rival):
        capacity=self.kick_capacity(ball-self.pos)
        best=None
        for degrees in (-77,-55,-38,-20,0,20,38,55,77):
            lane=cmath.rect(1,degrees*DEG)
            adjust=3*lane-self.velocity
            push=adjust*min(1,capacity/max(.01,abs(adjust)))
            velocity=self.velocity+push
            if velocity.real<.35:
                continue
            other,stop=self.race(rival,self.rival_velocity,ball,velocity,self.rival_speed,.5)
            us,meet=self.race(self.pos,self.body_speed*self.rot,ball,velocity,.98,1.4)
            score=.8*(stop.real-ball.real)+1.7*min(8,other-us)+.3*abs(stop.imag)
            if best is None or score>best[0]:
                best=score,push
        if best:
            self.kicked=tick
            return f"(kick {100*abs(best[1])/capacity:.2f} {angle(best[1]/self.rot):.2f})"
        return None

    def defend_run(self, point, ball):
        target=(point-self.pos)/self.rot
        facing=(ball-self.pos)/self.rot
        # Backpedal while watching a nearby shooter when the adjustment is small.
        if abs(target)<7 and abs(angle(target))>145 and abs(angle(facing))<40:
            return f"(dash {-min(100,30*abs(target)):.1f})"
        return self.run_to(point)

    def race(self, origin, motion, ball, decay_velocity, speed, delay):
        """First sample within control distance, accounting for momentum."""
        point=ball
        drift=decay_velocity
        for t in range(1,38):
            point+=drift
            drift*=.94
            if abs(point.real)>52.5 or abs(point.imag)>34:
                break
            if abs(point-origin-motion*min(2,t)) <= .95+speed*max(0,t-delay):
                return t,point
        return 39,point

    def see(self,tick,objects):
        command=super().see(tick,objects)
        rel=objects.get("b")
        if self.mode!="play_on" or self.restart_pending or rel is None or self.ball is None:
            return command
        if abs(rel)<=1.09 or tick-self.pt>3:
            return command
        ball=self.ball
        goal=-52.5+0j
        # A visible incoming shot takes precedence over marking the kicker.
        v=self.velocity
        if v.real<-.24:
            fraction=(goal.real-ball.real)/v.real
            if 0<fraction<1/.06 and abs(ball.imag+v.imag*fraction)<8:
                time,point=self.race(self.pos,self.body_speed*self.rot,ball,v,.99,.7)
                if time==39:
                    point=complex(-51.4,limit(ball.imag+v.imag*fraction,-6.8,6.8))
                return self.defend_run(point,ball)
        if self.rival is None or tick-self.rt>7:
            return command
        rival=self.rival+self.rival_velocity*min(2,tick-self.rt)
        our_t,our_ball=self.race(self.pos,self.body_speed*self.rot,ball,v,.98,.7)
        opp_t,opp_ball=self.race(rival,self.rival_velocity,ball,v,self.rival_speed,.5)
        if our_t<=opp_t+self.safety_margin or abs(rival-ball)>15 and opp_t>10:
            return command
        # Opponent reaches the ball first. Choose between pressure and covering
        # both posts using the angle bisector, biased toward observed releases.
        left=(goal+6.6j-opp_ball)
        right=(goal-6.6j-opp_ball)
        bisector=left/max(.01,abs(left))+right/max(.01,abs(right))
        bisector/=max(.01,abs(bisector))
        lane=.78*bisector+.22*self.passing_lane(opp_ball)
        # Cover the likely shooting cone from the goal side of the ball.
        # Far from the goal the rival still has to carry it into range.
        goal_distance=abs(opp_ball-goal)
        depth=limit(goal_distance*0.82,3,28)
        point=opp_ball+depth*lane
        point=complex(limit(point.real,-50.8,20),limit(point.imag,-30,30))
        if abs(self.pos-opp_ball)<5 and self.pos.real<opp_ball.real-1:
            point=opp_ball+1.3*lane
        if abs(point-self.pos)<1.1:
            return self.run_to(opp_ball) if abs(rival-ball)<2.5 else command
        return self.defend_run(point,ball)

    def opening(self,tick,ball):
        arm=max(range(3),key=lambda i:(self.opening_value[i]+(.8,.65,.25)[i])/
                (self.opening_count[i]+1)+.18/math.sqrt(self.opening_count[i]+1))
        side=1 if self.rival is None or self.rival.imag<=0 else -1
        angle_off=(self.opening_angle,-self.opening_angle,self.opening_angle*.45)[arm]*side
        self.kicked=tick
        self.restart_pending=True
        self.active_opening=arm,tick
        return f"(kick {self.opening_power} {angle((52.5-ball)/self.rot)+angle_off:.2f})"


class Miranha(Sentinela):
    """Online field-position model plus a score-aware first-touch planner."""
    risk_weight = 2.4
    opening_angle = 32
    opening_power = 100
    lead_bonus = 1.2

    def __init__(self, side, team):
        super().__init__(side, team)
        self.ball_decay = .94
        self.score = {"l": 0, "r": 0}
        self.zone_motion = {}
        self.touch_rewards = {}
        self.trial = None
        self.history_frame = None

    def referee(self, mode):
        goal = re.fullmatch(r"goal_([lr])_(\d+)", mode)
        if goal:
            self.score[goal[1]] = int(goal[2])
            if self.trial:
                self.reward(1 if goal[1] == self.letter else -1)
        if mode != "play_on":
            self.trial = None
            self.history_frame = None
            self.kick_forecast = None
        return super().referee(mode)

    def goal_difference(self):
        return self.score[self.letter]-self.score["r" if self.letter=="l" else "l"]

    def zone(self, point):
        return (0 if point.real < -17.5 else 2 if point.real > 17.5 else 1,
                -1 if point.imag < -11 else 1 if point.imag > 11 else 0)

    def after_command(self, action, tick):
        # Preserve a short-lived odometry prediction through visual occlusion.
        if self.ball is None or self.bt!=tick or not action or not action.startswith("(kick "):
            return
        power,direction=map(float,action[6:-1].split())
        acceleration=self.kick_capacity(self.ball-self.pos)*power/100
        velocity=self.velocity+self.rot*cmath.rect(acceleration,direction*DEG)
        self.kick_forecast=(tick,self.ball,velocity*min(1,3/max(.01,abs(velocity))))

    def recover_ball(self,tick):
        if self.ball is None or not 0<tick-self.bt<=10:
            return None
        start,ball,v=self.bt,self.ball,self.velocity
        guess=getattr(self,"kick_forecast",None)
        if guess and guess[0]==start:
            start,ball,v=guess
        elapsed=tick-start
        ahead=ball+v*((1-self.ball_decay**elapsed)/(1-self.ball_decay))
        if abs(ahead.imag)>34.5 or abs(ahead.real)>53:
            return None
        rel=(ahead-self.pos)/self.rot
        bearing=angle(rel)
        if abs(bearing)<16:
            if abs(rel)>4 and elapsed<=3:
                return "(dash 70)"
            return None
        return f"(turn {limit(bearing*(1+5*abs(self.body_speed)),-180,180):.2f})"

    def reward(self, value):
        _,_,key = self.trial
        total,count = self.touch_rewards.get(key,(0.,0.))
        self.touch_rewards[key] = (.85*total+limit(value,-1,1),.85*count+1)
        self.trial = None

    def see(self,tick,objects):
        action = super().see(tick,objects)
        if self.mode!="play_on" or self.ball is None:
            return action
        rel=objects.get("b")
        if (not self.restart_pending and rel is not None and self.pt==tick and
                1.09<abs(rel)<1.72 and rel.real>0 and abs(rel.imag)<.55):
            duel=self.rival is not None and tick-self.rt<=3 and abs(self.rival-self.ball)<2.6
            if duel and self.pos.real<self.ball.real and self.ball.real>4:
                target_y=-4.3 if self.rival.imag>=self.ball.imag else 4.3
                target=complex(52.5,target_y)
                direction=angle((target-self.ball)/self.rot)
                if abs(direction)<38 and abs(target-self.ball)<34:
                    return f"(tackle {direction:.1f} false)"
        if "b" not in objects and self.mode=="play_on":
            recovery=self.recover_ball(tick)
            if recovery:
                return recovery
        if self.rt==tick and self.pt==tick and "b" in objects:
            if self.history_frame is not None:
                before,origin,key = self.history_frame
                elapsed=tick-before
                if 0<elapsed<=3:
                    motion=(self.rival-origin)/elapsed
                    if abs(motion)<1.45:
                        total,count=self.zone_motion.get(key,(0j,0.))
                        self.zone_motion[key]=(.9*total+motion,.9*count+1)
            self.history_frame=tick,self.rival,self.zone(self.ball)
        if self.trial and "b" in objects:
            start,origin,key=self.trial
            if tick-start>=14:
                race_advantage=0
                if self.rival is not None and tick-self.rt<=6:
                    race_advantage=limit((abs(self.rival-self.ball)-abs(self.pos-self.ball))/7,-1,1)
                self.reward(.55*race_advantage+.45*(self.ball.real-origin.real)/12)
        return action

    def predicted_motion(self,rival,ball):
        forecast=super().predicted_motion(rival,ball)
        motion,count=self.zone_motion.get(self.zone(ball),(0j,0.))
        return (forecast*16+motion)/(16+count)

    def race(self,origin,motion,ball,velocity,speed,delay):
        point=ball
        for t in range(1,38):
            point+=velocity
            velocity*=self.ball_decay
            if abs(point.real)>52.5 or abs(point.imag)>34:
                break
            if abs(point-origin-motion*min(2,t)) <= .95+speed*max(0,t-delay):
                return t,point
        return 39,point

    def budget(self,action,tick):
        if (action and action.startswith("(dash ") and self.mode=="play_on"
                and self.ball is not None and self.rival is not None and tick-self.rt<5
                and self.stamina>2400 and abs(self.ball-self.pos)<13):
            ours=abs(self.pos-self.ball)
            theirs=abs(self.rival-self.ball)
            if abs(ours-theirs)<4 and ours>1.2:
                return action
        return super().budget(action,tick)

    def with_ball(self,tick,ball,rival):
        if self.mode!="play_on" or self.restart_pending or rival is None:
            return super().with_ball(tick,ball,rival)
        shot=self.plan_touch(tick,ball,rival)
        if shot:
            return shot
        if abs(rival-ball)>18:
            return self.carry(tick,ball,rival)
        capacity=self.kick_capacity(ball-self.pos)
        heading=(52.5-ball)/max(.01,abs(52.5-ball))
        motion=self.predicted_motion(rival,ball)
        urgency=self.risk_weight+self.lead_bonus*(self.goal_difference()>0)+1.0*(ball.real<-20)
        best=None
        for degrees in (-64,-42,-25,-12,0,12,25,42,64):
            lane=heading*cmath.rect(1,degrees*DEG)
            category=0 if abs(degrees)<20 else (1 if degrees>0 else -1)
            key=self.zone(ball),category
            total,count=self.touch_rewards.get(key,(0.,0.))
            for power in (1.25,1.85,2.45,3.0):
                push=power*lane-self.velocity
                push*=min(1,capacity/max(.01,abs(push)))
                velocity=self.velocity+push
                ours,meet=self.race(self.pos,self.body_speed*self.rot,ball,velocity,.96,
                                    1.4+abs(angle(lane/self.rot))/110)
                theirs,cut=self.race(rival,motion,ball,velocity,self.rival_speed,.8)
                if ours==39:
                    continue
                margin=limit(theirs-ours,-12,7)
                progress=abs(52.5-ball)-abs(52.5-meet)
                edge=max(0,abs(meet.imag)-26)
                next_shot=limit((42-abs(52.5-meet))/6,0,3)
                score=urgency*margin+progress-.14*ours-.8*edge+next_shot+3*total/(count+2)
                if best is None or score>best[0]:
                    best=score,push,key
        if best is None:
            return self.escape(tick,ball,rival,False)
        if self.trial is None:
            self.trial=tick,ball,best[2]
        self.kicked=tick
        return f"(kick {100*abs(best[1])/capacity:.2f} {angle(best[1]/self.rot):.2f})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("team", nargs="?", default="MiranhaFC")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6000)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_+-]{1,16}",args.team):
        parser.error("Nome de equipe inválido.")
    
    try:
        play(args)
    except KeyboardInterrupt:
        pass
    except (RuntimeError,OSError) as exc:
        parser.exit(1,f"Falha de conexão: {exc}\n")


if __name__ == "__main__":
    main()

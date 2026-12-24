"""When the heart shows, how it turns and how it beats. Frame numbers are those of the 24 fps clip."""
import math

FIRST, LAST = 108, 239  # frames that are changed; the rest of the clip stays as it is
IN, OUT = (108, 130), (214, 239)  # brain -> heart while the back of the head shows, heart -> brain as the face returns
FRONT = 185  # the heart faces the viewer here, in the middle of its turn
BEAT = 22  # frames per heartbeat (65 a minute)
SIZE = 550  # heart picture in pixels, 4.1 units wide
CENTRE_Y = 405


def smooth(x, a, b):
    t = min(max((x - a) / (b - a), 0), 1)
    return t * t * (3 - 2 * t)


def share(n):
    """0 = brain, 1 = heart."""
    return smooth(n, *IN) if n < FRONT else 1 - smooth(n, *OUT)


def angle(n):
    return (n - FRONT) * 1.5  # the head turns 360 degrees in 240 frames


def beat(n):
    p = ((n - IN[1]) % BEAT) / BEAT
    return math.exp(-(((p - 0.10) / 0.055) ** 2)) + 0.5 * math.exp(-(((p - 0.32) / 0.07) ** 2))


def scale(n):
    return (0.8 + 0.2 * share(n)) * (1 + 0.045 * beat(n))

"""Where things are, how the body turns and when it moves. Frame numbers are those of brain.mp4 (24 fps, 240 = a full turn)."""
import math

START = 70  # the loop starts and ends here: head in profile, facing the text, with the brain
DOWN, UP = (184, 214), (280, 310)  # the view goes down to the chest, and back up to the head (310 is 70 of the next turn)
TOP, ZOOM, SIDE = 770, 0.81, -110  # at the chest: the body row at the top of the picture, the size, and pixels to the right
AXIS, FRONT = 980, 10  # the body turns around this picture column, and faces us at this frame
BODY_BOX = (260, 1700, 980, 2130)  # x0, x1, y0, y1 of the modelled chest; the clip itself ends at row 1080
HEART_BOX = (700, 1280, 1046, 1656)
HEART = (0.40, -0.5, -2.61)  # middle of the heart: a bit to the body's left, behind the breastbone (100-pixel units)
SIZE = 1.54  # of the heart, at the scale of this body
BEAT = 22  # frames per heartbeat (65 a minute)


def angle(n):
    return (n - FRONT) * 1.5  # degrees


def beat(n):
    p = ((n - DOWN[0]) % 240 % BEAT) / BEAT
    return math.exp(-(((p - 0.10) / 0.055) ** 2)) + 0.5 * math.exp(-(((p - 0.32) / 0.07) ** 2))


def smooth(t):
    t = min(max(t, 0), 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def move(n):
    """0 = at the head, 1 = at the chest."""
    n = n if n >= START else n + 240
    return smooth((n - DOWN[0]) / (DOWN[1] - DOWN[0])) - smooth((n - UP[0]) / (UP[1] - UP[0]))

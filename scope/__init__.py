"""A subset of the SCOPE console's library modules, copied in and used as a library.

SCOPE is a separate project: an independent Spot control console. Nine of its
modules do the RGB-D projection, mapping, recording and login work this
application needs, so they are vendored here under their original package name
rather than reimplemented. Nothing in this package commands the robot.
"""

__version__ = "0.1.0"

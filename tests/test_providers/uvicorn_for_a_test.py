"""Runs uvicorn, with its own arguments, for as long as the process that started it is there.

The one who starts it gives it a pipe for its stdin. The system closes the pipe when that process ends, a killed one
too, so a test run that is cut leaves no server behind.
"""

import os
from threading import Thread

import uvicorn


def _end_with_the_pipe() -> None:
    # waits until there is no one to write
    os.read(0, 1)
    os._exit(1)


if __name__ == "__main__":
    Thread(target=_end_with_the_pipe, daemon=True).start()
    uvicorn.main()

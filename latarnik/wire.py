"""The language on the wire.

Every message starts with 16 bytes: operation (u16), note (u16), epoch (u32), position (u32), count (u32).
An operation is a number that both sides already know, so a message names the work instead of describing it.

An epoch is one version of the truth. When a guess turns out wrong, the coordinator raises the epoch, and every
stage may throw away waiting work of an older one.
"""
import re
import socket
import struct

PROTOCOL = 1
HEADER = struct.Struct("<HHIII")
TOKENS, ROWS, BYE, HELLO, TELL, GUESS = 1, 2, 3, 4, 5, 6
PART, THINGS, SORRY = 7, 8, 9
# TOKENS: run these tokens from `position` on, and forget everything you hold at or after it.
# ROWS:   the same, but the input is hidden rows. A stage also answers with ROWS: its result for these positions.
# HELLO:  sent once by a stage: epoch = protocol, position = width of a row (0: a guesser), then 128 bytes about its model.
# TELL:   to a guesser: the text continues with these tokens from `position` on, and so many of its words are the truth.
# GUESS:  from a guesser: its tokens from `position` on. For both, the epoch counts the versions of the text.
#         A drafter (dspark.py) is told rows besides the tokens, and adds to its one token how sure it is.
# PART:   to a part of a model with side doors: these tokens from `position` on, and then the things that it needs besides (part_chain.py).
# THINGS: its answer: what it cost, and the things that come out. SORRY: it cannot (a drafter neither), and 128 bytes say why.
HELLO_BYTES = 128


def receive(sock, size):
    data = bytearray(size)
    view, got = memoryview(data), 0
    while got < size:
        n = sock.recv_into(view[got:])
        if not n:
            raise EOFError("the other side closed the connection")
        got += n
    return data


def label(sock):
    """What a far machine says about itself after HELLO, or about its trouble after SORRY. It gets printed, so nothing in it may steer a terminal."""
    return re.sub("[^ -~]", "?", bytes(receive(sock, HELLO_BYTES)).rstrip(b"\0").decode(errors="replace"))


def send(sock, op, epoch=0, position=0, count=0, payload=b"", note=0):
    sock.sendall(b"".join((HEADER.pack(op, note, epoch, position, count), payload)))


def tune(sock):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # small messages must not wait for company
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    # Ask a silent neighbour after 10 seconds whether it is still there, and give up after 40. The system would wait for two hours.
    for name, value in (("TCP_KEEPIDLE", 10), ("TCP_KEEPINTVL", 5), ("TCP_KEEPCNT", 6), ("TCP_USER_TIMEOUT", 40000)):
        if hasattr(socket, name):   # the last one, on Linux only: the same for something that we have sent
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), value)
    for option in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        sock.setsockopt(socket.SOL_SOCKET, option, 1 << 21)

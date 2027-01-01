"""Ping-pong and throughput between two machines. stdlib only.
server: python netbench.py serve BIND_IP PORT ALLOWED_IP SECONDS   (exits by itself)
client: python netbench.py run SERVER_IP PORT OUT.json"""
import json, socket, struct, sys, threading, time
H = struct.Struct('<II')                      # bytes that follow, bytes wanted back
def rx(s, n):
    b = bytearray(n); v = memoryview(b); g = 0
    while g < n:
        k = s.recv_into(v[g:])
        if not k: raise EOFError
        g += k
    return b
def serve(ip, port, allowed, secs):
    end = time.time() + secs; blob = b'\x5a' * (1 << 22)
    def udp():
        u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.bind((ip, port)); u.settimeout(1)
        while time.time() < end:
            try: d, a = u.recvfrom(65535)
            except socket.timeout: continue
            except OSError: continue
            # a sender's address can be forged in UDP, so never answer with more than a little
            if a[0] == allowed and len(d) >= 8: u.sendto(blob[:min(H.unpack_from(d)[1], 2048)], a)
    threading.Thread(target=udp, daemon=True).start()
    def conn(c):
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            while True:
                n, back = H.unpack(rx(c, 8))
                if max(n, back) > 1 << 22: return c.close()
                if n: rx(c, n)
                c.sendall(blob[:back])
        except (EOFError, OSError): pass
    t = socket.socket(); t.setsockopt(socket.SOL_SOCKET, getattr(socket, 'SO_EXCLUSIVEADDRUSE', socket.SO_REUSEADDR), 1); t.bind((ip, port)); t.listen(4); t.settimeout(1)
    while time.time() < end:
        try: c, a = t.accept()
        except socket.timeout: continue
        if a[0] != allowed: c.close(); continue
        c.settimeout(None); threading.Thread(target=conn, args=(c,), daemon=True).start()
def stats(x):
    x = sorted(x); q = lambda p: round(x[min(len(x)-1, int(p*len(x)))]*1e6, 1)
    return dict(n=len(x), p50_us=q(.5), p90_us=q(.9), p99_us=q(.99), min_us=q(0), max_us=round(x[-1]*1e6, 1))
def run(ip, port, out):
    R = {}; pc = time.perf_counter
    s = socket.create_connection((ip, port)); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    def pp(up, down, n):
        m = H.pack(up, down) + b'\xa5' * up; x = []
        for i in range(n + 50):
            a = pc(); s.sendall(m); rx(s, down); b = pc()
            if i >= 50: x.append(b - a)
        return stats(x)
    for up, down, n in ((56,64,3000),(2048,64,2000),(5120,64,2000),(10240,64,2000),(20480,64,1000),(40960,64,1000),(5120,5120,2000)):
        R[f'tcp {up}B->{down}B'] = pp(up, down, n)
    def rate(up, down, secs=4):
        m = H.pack(up, down) + b'\xa5' * up; a = pc(); k = 0
        while pc() - a < secs: s.sendall(m); rx(s, down); k += 1
        return round(k * max(up, down) * 8 / (pc() - a) / 1e6, 1)
    R['tcp_up_mbps'] = rate(1 << 22, 8); R['tcp_down_mbps'] = rate(0, 1 << 22)
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.settimeout(.2); u.connect((ip, port))
    for up, down, n in ((64,64,3000),(1400,64,2000)):
        x = []; lost = 0; m = H.pack(0, down) + b'\xa5' * (up - 8)
        for i in range(n):
            a = pc(); u.send(m)
            try: u.recv(65535); x.append(pc() - a)
            except (socket.timeout, OSError): lost += 1
            if lost > 20: break
        R[f'udp {up}B->{down}B'] = dict(stats(x), lost=lost) if x else dict(lost=lost)
    json.dump(R, open(out, 'w'), indent=1)
    for k, v in R.items(): print(k, v)
if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'serve': serve(a[2], int(a[3]), a[4], float(a[5]))
    else: run(a[2], int(a[3]), a[4])

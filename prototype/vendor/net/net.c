// Minimal blocking TCP for the `net` Blood package: listen, accept, read, write, close.
//
// Deliberately small. Every function is a thin, checked wrapper over one syscall family and returns a
// negative sentinel on failure, with the errno available from `bi_net_errno`. No allocation happens
// here: buffers are borrowed from Blood slices, so the shim owns no memory and cannot leak.
//
// Two choices worth stating:
//   - `bi_srv_open` binds to 127.0.0.1 unless `any_iface` is nonzero. An inference server that starts
//     listening on every interface because nobody thought about it is a habit worth not having.
//   - `bi_srv_write` sends with MSG_NOSIGNAL and loops until everything is written. A client that
//     disconnects mid-response must give an error to the caller, not a SIGPIPE that kills the process
//     with a model's worth of VRAM allocated.
#include <errno.h>
#include <string.h>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <sys/time.h>

#define BI_NET_ERR_OPEN   (-1)
#define BI_NET_ERR_BIND   (-2)
#define BI_NET_ERR_LISTEN (-3)
#define BI_NET_ERR_ACCEPT (-4)
#define BI_NET_ERR_READ   (-5)
#define BI_NET_ERR_WRITE  (-6)
#define BI_NET_ERR_CLOSE  (-7)
#define BI_NET_ERR_SOCKOPT (-8)

static int g_errno = 0;

/// The errno left by the last failing call, for a readable error message in Blood.
int32_t bi_net_errno(void) { return (int32_t) g_errno; }

/// A short description of the last failure, e.g. "Address already in use". NUL-terminated, no
/// trailing newline; never NULL.
const char * bi_net_strerror(void) { return strerror(g_errno == 0 ? EINVAL : g_errno); }

/// Binds and listens. `out` receives the listening descriptor. 0 on success, negative otherwise.
int32_t bi_srv_open(int32_t port, int32_t backlog, int32_t any_iface, int64_t * out) {
    if (out == NULL) { g_errno = EINVAL; return BI_NET_ERR_OPEN; }
    *out = -1;
    if (port < 0 || port > 65535) { g_errno = EINVAL; return BI_NET_ERR_OPEN; }
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { g_errno = errno; return BI_NET_ERR_OPEN; }
    int one = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) != 0) {
        g_errno = errno; close(fd); return BI_NET_ERR_SOCKOPT;
    }
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(any_iface ? INADDR_ANY : INADDR_LOOPBACK);
    a.sin_port = htons((unsigned short) port);
    if (bind(fd, (struct sockaddr *) &a, sizeof a) != 0) {
        g_errno = errno; close(fd); return BI_NET_ERR_BIND;
    }
    if (listen(fd, backlog > 0 ? backlog : 8) != 0) {
        g_errno = errno; close(fd); return BI_NET_ERR_LISTEN;
    }
    *out = (int64_t) fd;
    return 0;
}

/// Nagle off. A streamed token is a few bytes and Nagle holds it until a second one is ready to fill a
/// segment, which is exactly the stall a streamed reply must not have on the last token of a frame.
int32_t bi_srv_nodelay(int64_t fd) {
    if (fd < 0) { g_errno = EINVAL; return BI_NET_ERR_SOCKOPT; }
    int one = 1;
    if (setsockopt((int) fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one) != 0) {
        g_errno = errno; return BI_NET_ERR_SOCKOPT;
    }
    return 0;
}

/// Blocks for one client. `out` receives the connection descriptor.
int32_t bi_srv_accept(int64_t lfd, int64_t * out) {
    if (out == NULL) { g_errno = EINVAL; return BI_NET_ERR_ACCEPT; }
    *out = -1;
    for (;;) {
        int fd = accept((int) lfd, NULL, NULL);
        if (fd >= 0) { *out = (int64_t) fd; return 0; }
        if (errno != EINTR) { g_errno = errno; return BI_NET_ERR_ACCEPT; }
    }
}

/// Receive timeout on a connection, so a silent client cannot pin the model forever.
int32_t bi_srv_timeout(int64_t fd, int32_t ms) {
    struct timeval tv;
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    if (setsockopt((int) fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv) != 0) {
        g_errno = errno; return BI_NET_ERR_SOCKOPT;
    }
    if (setsockopt((int) fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv) != 0) {
        g_errno = errno; return BI_NET_ERR_SOCKOPT;
    }
    return 0;
}

/// Reads up to `cap` bytes. Returns the count, 0 at a clean end of stream, negative on error.
int64_t bi_srv_read(int64_t fd, uint8_t * buf, int64_t cap) {
    if (buf == NULL || cap <= 0) { g_errno = EINVAL; return BI_NET_ERR_READ; }
    ssize_t n = recv((int) fd, buf, (size_t) cap, 0);
    if (n < 0) { g_errno = errno; return BI_NET_ERR_READ; }
    return (int64_t) n;
}

/// Writes all `len` bytes. Returns `len`, or negative on error (including a peer that went away).
int64_t bi_srv_write(int64_t fd, const uint8_t * buf, int64_t len) {
    if (buf == NULL || len < 0) { g_errno = EINVAL; return BI_NET_ERR_WRITE; }
    int64_t done = 0;
    while (done < len) {
        ssize_t n = send((int) fd, buf + done, (size_t) (len - done), MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            g_errno = errno;
            return BI_NET_ERR_WRITE;
        }
        if (n == 0) { g_errno = EPIPE; return BI_NET_ERR_WRITE; }
        done += (int64_t) n;
    }
    return done;
}

/// Closes a descriptor. Closing an already-closed descriptor is refused rather than guessed at.
int32_t bi_srv_close(int64_t fd) {
    if (fd < 0) { g_errno = EINVAL; return BI_NET_ERR_CLOSE; }
    if (close((int) fd) != 0) { g_errno = errno; return BI_NET_ERR_CLOSE; }
    return 0;
}

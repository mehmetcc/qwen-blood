#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

int32_t qb_http_listen(uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &opt, sizeof(opt));
#endif

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);

    if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        close(fd);
        return -2;
    }
    if (listen(fd, 16) < 0) {
        close(fd);
        return -3;
    }
    return fd;
}

int32_t qb_http_accept(int32_t listen_fd) {
    struct sockaddr_in cli;
    socklen_t len = sizeof(cli);
    int fd = -1;
    do {
        fd = accept(listen_fd, (struct sockaddr*)&cli, &len);
    } while (fd < 0 && errno == EINTR);
    if (fd >= 0) {
        int opt = 1;
#ifdef SO_NOSIGPIPE
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &opt, sizeof(opt));
#endif
        struct timeval tv;
        tv.tv_sec = 30;
        tv.tv_usec = 0;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }
    return fd;
}

// Returns bytes read (>= 0), -2 if payload exceeds cap (413), or -1 on error.
int64_t qb_http_read_req(int32_t fd, uint8_t* buf, uint64_t cap) {
    if (fd < 0 || !buf || cap == 0) return -1;
    size_t total = 0;
    size_t content_len = 0;
    size_t header_end = 0;

    while (total < (size_t)cap) {
        ssize_t n = recv(fd, buf + total, (size_t)cap - total, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;
        total += (size_t)n;

        if (header_end == 0 && total >= 4) {
            for (size_t i = 0; i + 3 < total; ++i) {
                if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n') {
                    header_end = i + 4;
                    for (size_t j = 0; j + 15 < header_end; ++j) {
                        if (strncasecmp((const char*)(buf + j), "Content-Length:", 15) == 0) {
                            char* endp = NULL;
                            unsigned long long parsed = strtoull((const char*)(buf + j + 15), &endp, 10);
                            if (parsed > (unsigned long long)cap || parsed > (unsigned long long)(cap - header_end)) {
                                return -2; // Payload too large / overflow guard
                            }
                            content_len = (size_t)parsed;
                            break;
                        }
                    }
                    break;
                }
            }
        }
        if (header_end > 0 && total >= header_end + content_len) {
            break;
        }
    }
    if (header_end == 0 && total >= (size_t)cap) {
        return -2;
    }
    return (int64_t)total;
}

int32_t qb_http_write_all(int32_t fd, const uint8_t* data, uint64_t len) {
    size_t sent = 0;
    while (sent < (size_t)len) {
        ssize_t n = send(fd, data + sent, (size_t)len - sent, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

void qb_http_close(int32_t fd) {
    if (fd >= 0) close(fd);
}

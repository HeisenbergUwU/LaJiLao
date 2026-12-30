#include "lajilao/server/http.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cctype>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace lajilao::http
{
    namespace
    {
        std::string to_lower(std::string s)
        {
            for (char &c : s)
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return s;
        }

        std::string trim(std::string_view sv)
        {
            size_t b = 0;
            size_t e = sv.size();
            while (b < e && (sv[b] == ' ' || sv[b] == '\t'))
                ++b;
            while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t'))
                --e;
            return std::string(sv.substr(b, e - b));
        }

        const char *status_text(int status)
        {
            switch (status)
            {
            case 200:
                return "OK";
            case 400:
                return "Bad Request";
            case 401:
                return "Unauthorized";
            case 404:
                return "Not Found";
            case 405:
                return "Method Not Allowed";
            case 409:
                return "Conflict";
            case 410:
                return "Gone";
            case 413:
                return "Payload Too Large";
            case 499:
                return "Client Closed Request";
            case 500:
                return "Internal Server Error";
            case 503:
                return "Service Unavailable";
            default:
                return "Error";
            }
        }

        std::string json_escape(const std::string &s)
        {
            std::string out;
            out.reserve(s.size() + 8);
            for (const char c : s)
            {
                switch (c)
                {
                case '"':
                    out += "\\\"";
                    break;
                case '\\':
                    out += "\\\\";
                    break;
                case '\n':
                    out += "\\n";
                    break;
                case '\r':
                    out += "\\r";
                    break;
                case '\t':
                    out += "\\t";
                    break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20)
                    {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x",
                                      static_cast<unsigned char>(c));
                        out += buf;
                    }
                    else
                    {
                        out.push_back(c);
                    }
                    break;
                }
            }
            return out;
        }
    } // namespace

    HttpParseResult parse_http_request(std::string_view raw, HttpRequest &out, size_t &consumed,
                                       size_t max_body_bytes)
    {
        out = HttpRequest{};
        consumed = 0;
        const size_t head_end = raw.find("\r\n\r\n");
        if (head_end == std::string_view::npos)
            return raw.size() > 64u * 1024u ? HttpParseResult::Error : HttpParseResult::Incomplete;
        if (head_end > 64u * 1024u)
            return HttpParseResult::Error;

        const std::string_view head = raw.substr(0, head_end);
        size_t line_end = head.find("\r\n");
        if (line_end == std::string_view::npos)
            line_end = head.size();
        const std::string_view request_line = head.substr(0, line_end);
        const size_t sp1 = request_line.find(' ');
        const size_t sp2 = sp1 == std::string_view::npos
                               ? std::string_view::npos
                               : request_line.find(' ', sp1 + 1);
        if (sp1 == std::string_view::npos || sp2 == std::string_view::npos ||
            request_line.find(' ', sp2 + 1) != std::string_view::npos)
            return HttpParseResult::Error;
        out.method = std::string(request_line.substr(0, sp1));
        out.target = std::string(request_line.substr(sp1 + 1, sp2 - sp1 - 1));
        const std::string_view version = request_line.substr(sp2 + 1);
        if (out.method.empty() || out.target.empty() || out.target[0] != '/' ||
            version.rfind("HTTP/", 0) != 0)
            return HttpParseResult::Error;
        const size_t qpos = out.target.find('?');
        if (qpos == std::string::npos)
        {
            out.path = out.target;
        }
        else
        {
            out.path = out.target.substr(0, qpos);
            out.query = out.target.substr(qpos + 1);
        }

        size_t pos = line_end == head.size() ? head.size() : line_end + 2;
        while (pos < head.size())
        {
            size_t next = head.find("\r\n", pos);
            if (next == std::string_view::npos)
                next = head.size();
            const std::string_view line = head.substr(pos, next - pos);
            const size_t colon = line.find(':');
            if (colon == std::string_view::npos || colon == 0)
                return HttpParseResult::Error;
            std::string name = to_lower(std::string(line.substr(0, colon)));
            out.headers[std::move(name)] = trim(line.substr(colon + 1));
            pos = next + 2;
        }

        size_t content_length = 0;
        const auto cl_it = out.headers.find("content-length");
        if (cl_it != out.headers.end())
        {
            const std::string &v = cl_it->second;
            if (v.empty())
                return HttpParseResult::Error;
            size_t n = 0;
            for (const char c : v)
            {
                if (c < '0' || c > '9')
                    return HttpParseResult::Error;
                n = n * 10 + static_cast<size_t>(c - '0');
                if (n > max_body_bytes)
                    return HttpParseResult::Error;
            }
            content_length = n;
        }
        const size_t body_start = head_end + 4;
        if (raw.size() < body_start + content_length)
            return HttpParseResult::Incomplete;
        out.body.assign(raw.data() + body_start, content_length);
        consumed = body_start + content_length;
        return HttpParseResult::Ok;
    }

    ResponseWriter::ResponseWriter(int fd) : fd_(fd) {}
    ResponseWriter::~ResponseWriter() = default;

    namespace
    {
        bool write_all(int fd, const char *data, size_t n)
        {
            size_t off = 0;
            while (off < n)
            {
                const ssize_t sent = ::send(fd, data + off, n - off, MSG_NOSIGNAL);
                if (sent < 0)
                {
                    if (errno == EINTR)
                        continue;
                    return false;
                }
                if (sent == 0)
                    return false;
                off += static_cast<size_t>(sent);
            }
            return true;
        }
    } // namespace

    bool ResponseWriter::send_json(int status, const std::string &body)
    {
        if (started_)
            return false;
        started_ = true;
        std::string head = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) +
                           "\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(body.size()) +
                           "\r\nConnection: close\r\n\r\n";
        ok_ = write_all(fd_, head.data(), head.size()) &&
              write_all(fd_, body.data(), body.size());
        return ok_;
    }

    bool ResponseWriter::send_content(int status, const std::string &content_type,
                                      const std::string &body)
    {
        if (started_)
            return false;
        started_ = true;
        std::string head = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) +
                           "\r\nContent-Type: " + content_type +
                           "\r\nContent-Length: " + std::to_string(body.size()) +
                           "\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff"
                           "\r\nConnection: close\r\n\r\n";
        ok_ = write_all(fd_, head.data(), head.size()) &&
              write_all(fd_, body.data(), body.size());
        return ok_;
    }

    bool ResponseWriter::send_error(int status, const std::string &message)
    {
        if (started_)
            return false;
        const std::string type = status >= 500 ? "server_error" : "invalid_request_error";
        const std::string body = "{\"error\":{\"message\":\"" + json_escape(message) +
                                 "\",\"type\":\"" + type + "\"}}";
        return send_json(status, body);
    }

    bool ResponseWriter::start_sse()
    {
        if (started_)
            return false;
        started_ = true;
        const std::string head =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
        ok_ = write_all(fd_, head.data(), head.size());
        return ok_;
    }

    bool ResponseWriter::write_sse(const std::string &json_payload)
    {
        if (!started_ || !ok_)
            return false;
        const std::string frame = "data: " + json_payload + "\n\n";
        if (!write_all(fd_, frame.data(), frame.size()))
        {
            ok_ = false;
            return false;
        }
        return true;
    }

    bool ResponseWriter::peer_disconnected() const
    {
        if (fd_ < 0)
            return true;
        pollfd pfd{};
        pfd.fd = fd_;
        pfd.events = POLLIN;
#ifdef POLLRDHUP
        pfd.events |= POLLRDHUP;
#endif
        const int pr = ::poll(&pfd, 1, 0);
        if (pr < 0)
            return errno != EINTR && errno != EAGAIN;
        if (pr == 0)
            return false;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))
            return true;
#ifdef POLLRDHUP
        if (pfd.revents & POLLRDHUP)
            return true;
#endif
        if (pfd.revents & POLLIN)
        {
            char c = 0;
            const ssize_t n = ::recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT);
            if (n == 0)
                return true;
            if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
                return true;
        }
        return false;
    }

    bool ResponseWriter::end_sse()
    {
        if (!started_ || !ok_)
            return false;
        const std::string frame = "data: [DONE]\n\n";
        if (!write_all(fd_, frame.data(), frame.size()))
        {
            ok_ = false;
            return false;
        }
        return true;
    }

    HttpServer::HttpServer(std::string host, uint16_t port, Handler handler)
        : host_(std::move(host)), port_(port), handler_(std::move(handler))
    {
    }

    HttpServer::~HttpServer()
    {
        stop();
    }

    void HttpServer::start()
    {
        if (running_.load())
            return;
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags = AI_PASSIVE;
        addrinfo *res = nullptr;
        const std::string port_s = std::to_string(port_);
        const std::string bind_host =
            (host_.size() >= 2 && host_.front() == '[' && host_.back() == ']')
                ? host_.substr(1, host_.size() - 2)
                : host_;
        const bool wildcard_v6 = bind_host == "::";
        const int rc = ::getaddrinfo(bind_host.empty() ? nullptr : bind_host.c_str(),
                                     port_s.c_str(), &hints, &res);
        if (rc != 0 || !res)
            throw std::runtime_error("http: getaddrinfo failed for " + host_ + ":" + port_s);
        int fd = -1;
        for (addrinfo *ai = res; ai; ai = ai->ai_next)
        {
            fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if (fd < 0)
                continue;
            int yes = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
            if (ai->ai_family == AF_INET6)
            {
                int v6only = wildcard_v6 ? 0 : 1;
                ::setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
            }
            if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, 16) == 0)
                break;
            ::close(fd);
            fd = -1;
        }
        ::freeaddrinfo(res);
        if (fd < 0)
            throw std::runtime_error("http: failed to bind " + host_ + ":" + port_s);

        sockaddr_storage bound{};
        socklen_t blen = sizeof(bound);
        if (::getsockname(fd, reinterpret_cast<sockaddr *>(&bound), &blen) == 0)
        {
            if (bound.ss_family == AF_INET6)
                port_ = ntohs(reinterpret_cast<const sockaddr_in6 *>(&bound)->sin6_port);
            else if (bound.ss_family == AF_INET)
                port_ = ntohs(reinterpret_cast<const sockaddr_in *>(&bound)->sin_port);
        }
        listen_fd_ = fd;
        running_.store(true);
        accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    }

    void HttpServer::stop()
    {
        if (!running_.exchange(false))
        {
            if (listen_fd_ >= 0)
            {
                ::close(listen_fd_);
                listen_fd_ = -1;
            }
            return;
        }
        if (listen_fd_ >= 0)
            ::shutdown(listen_fd_, SHUT_RDWR);
        if (accept_thread_.joinable())
            accept_thread_.join();
        if (listen_fd_ >= 0)
        {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        {
            std::unique_lock<std::mutex> lock(conn_mutex_);
            for (const int fd : client_fds_)
                ::shutdown(fd, SHUT_RDWR);
            conn_cv_.wait(lock, [this]() { return active_connections_ == 0; });
        }
    }

    void HttpServer::accept_loop()
    {
        while (running_.load())
        {
            pollfd pfd{};
            pfd.fd = listen_fd_;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 200);
            if (pr <= 0)
                continue;
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))
                break;
            if (!(pfd.revents & POLLIN))
                continue;
            sockaddr_storage peer{};
            socklen_t plen = sizeof(peer);
            const int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr *>(&peer), &plen);
            if (cfd < 0)
            {
                if (errno == EINTR)
                    continue;
                if (!running_.load())
                    break;
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(conn_mutex_);
                if (!running_.load())
                {
                    ::close(cfd);
                    break;
                }
                client_fds_.insert(cfd);
                ++active_connections_;
            }
            std::thread(&HttpServer::handle_connection, this, cfd).detach();
        }
    }

    void HttpServer::finish_connection(int fd)
    {
        ::close(fd);
        std::lock_guard<std::mutex> lock(conn_mutex_);
        client_fds_.erase(fd);
        if (active_connections_ > 0)
            --active_connections_;
        conn_cv_.notify_all();
    }

    void HttpServer::handle_connection(int fd)
    {
        struct FinishGuard
        {
            HttpServer *self;
            int fd;
            ~FinishGuard() { self->finish_connection(fd); }
        } finish_guard{this, fd};
        int yes = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
        timeval tv{30, 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        std::string raw;
        char buf[8192];
        HttpRequest req;
        size_t consumed = 0;
        HttpParseResult pr = HttpParseResult::Incomplete;
        while (running_.load())
        {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n < 0)
            {
                if (errno == EINTR)
                    continue;
                pr = HttpParseResult::Incomplete;
                break;
            }
            if (n == 0)
                break;
            raw.append(buf, static_cast<size_t>(n));
            if (raw.size() > 64u * 1024u + 16u * 1024u * 1024u)
            {
                ResponseWriter w(fd);
                w.send_error(413, "request too large");
                return;
            }
            pr = parse_http_request(raw, req, consumed);
            if (pr != HttpParseResult::Incomplete)
                break;
        }

        if (pr == HttpParseResult::Error)
        {
            ResponseWriter w(fd);
            w.send_error(400, "malformed HTTP request");
        }
        else if (pr == HttpParseResult::Ok)
        {
            ResponseWriter w(fd);
            try
            {
                if (!handler_)
                    w.send_error(500, "no handler");
                else
                    handler_(req, w);
            }
            catch (const std::exception &e)
            {
                if (!w.started())
                    w.send_error(500, e.what());
            }
            catch (...)
            {
                if (!w.started())
                    w.send_error(500, "unknown error");
            }
        }
    }

} // namespace lajilao::http

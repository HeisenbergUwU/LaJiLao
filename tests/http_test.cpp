#include "lajilao/server/http.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
    int g_failures = 0;
    int g_checks = 0;

#define CHECK(cond)                                                                 \
    do                                                                              \
    {                                                                               \
        ++g_checks;                                                                 \
        if (!(cond))                                                                \
        {                                                                           \
            ++g_failures;                                                           \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
        }                                                                           \
    } while (0)

    std::string http_request(const std::string &method, const std::string &path,
                             const std::string &body = "")
    {
        std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
        if (!body.empty() || method == "POST")
        {
            req += "Content-Type: application/json\r\n";
            req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
        }
        req += "\r\n";
        req += body;
        return req;
    }

    std::string send_raw(uint16_t port, const std::string &req)
    {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0)
            return {};
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0)
        {
            ::close(fd);
            return {};
        }
        timeval tv{10, 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        size_t off = 0;
        while (off < req.size())
        {
            const ssize_t n = ::send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
            if (n <= 0)
                break;
            off += static_cast<size_t>(n);
        }
        std::string resp;
        char buf[4096];
        while (true)
        {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0)
                break;
            resp.append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
        return resp;
    }

    void test_parser()
    {
        lajilao::http::HttpRequest req;
        size_t consumed = 0;
        const std::string raw =
            "POST /v1/completions?x=1 HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 12\r\n"
            "\r\n"
            "{\"prompt\":1}";
        CHECK(lajilao::http::parse_http_request(raw, req, consumed) ==
              lajilao::http::HttpParseResult::Ok);
        CHECK(req.method == "POST");
        CHECK(req.target == "/v1/completions?x=1");
        CHECK(req.path == "/v1/completions");
        CHECK(req.headers.at("content-type") == "application/json");
        CHECK(req.body == "{\"prompt\":1}");
        CHECK(consumed == raw.size());

        // Incomplete body must report Incomplete, not Ok.
        lajilao::http::HttpRequest req2;
        const std::string partial =
            "POST /x HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc";
        CHECK(lajilao::http::parse_http_request(partial, req2, consumed) ==
              lajilao::http::HttpParseResult::Incomplete);

        lajilao::http::HttpRequest req3;
        CHECK(lajilao::http::parse_http_request("GARBAGE\r\n\r\n", req3, consumed) ==
              lajilao::http::HttpParseResult::Error);
    }

    void test_server()
    {
        std::atomic<int> calls{0};
        lajilao::http::HttpServer server(
            "127.0.0.1", 0,
            [&](const lajilao::http::HttpRequest &req, lajilao::http::ResponseWriter &w)
            {
                ++calls;
                if (req.method == "GET" && req.path == "/health")
                {
                    w.send_json(200, "{\"status\":\"ok\"}");
                }
                else if (req.method == "POST" && req.path == "/echo")
                {
                    w.send_json(200, req.body);
                }
                else if (req.method == "GET" && req.path == "/sse")
                {
                    if (w.start_sse())
                    {
                        w.write_sse("{\"delta\":\"he\"}");
                        w.write_sse("{\"delta\":\"llo\"}");
                        w.end_sse();
                    }
                }
                else
                {
                    w.send_error(404, "not found");
                }
            });
        server.start();
        const uint16_t port = server.port();
        CHECK(port != 0);

        const std::string health = send_raw(port, http_request("GET", "/health"));
        CHECK(health.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(health.find("{\"status\":\"ok\"}") != std::string::npos);

        const std::string echo = send_raw(port, http_request("POST", "/echo", "{\"a\":1}"));
        CHECK(echo.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(echo.find("{\"a\":1}") != std::string::npos);

        const std::string missing = send_raw(port, http_request("GET", "/nope"));
        CHECK(missing.find("HTTP/1.1 404 Not Found") != std::string::npos);

        const std::string sse = send_raw(port, http_request("GET", "/sse"));
        CHECK(sse.find("Content-Type: text/event-stream") != std::string::npos);
        CHECK(sse.find("data: {\"delta\":\"he\"}\n\n") != std::string::npos);
        CHECK(sse.find("data: {\"delta\":\"llo\"}\n\n") != std::string::npos);

        // Malformed request should get a 400 and not kill the server.
        const std::string bad = send_raw(port, "BAD REQUEST\r\n\r\n");
        CHECK(bad.find("HTTP/1.1 400 Bad Request") != std::string::npos);
        const std::string after = send_raw(port, http_request("GET", "/health"));
        CHECK(after.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(calls.load() >= 5);

        server.stop();
    }

    void test_concurrent_connections()
    {
        std::atomic<bool> slow_started{false};
        lajilao::http::HttpServer server(
            "127.0.0.1", 0,
            [&](const lajilao::http::HttpRequest &req, lajilao::http::ResponseWriter &w)
            {
                if (req.path == "/slow")
                {
                    slow_started.store(true);
                    std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    w.send_json(200, "{\"slow\":true}");
                }
                else
                {
                    w.send_json(200, "{\"status\":\"ok\"}");
                }
            });
        server.start();
        const uint16_t port = server.port();

        std::string slow_resp;
        std::thread slow_client([&]()
        {
            slow_resp = send_raw(port, http_request("GET", "/slow"));
        });
        for (int i = 0; i < 500 && !slow_started.load(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        CHECK(slow_started.load());

        const auto t0 = std::chrono::steady_clock::now();
        const std::string health = send_raw(port, http_request("GET", "/health"));
        const auto t1 = std::chrono::steady_clock::now();
        const long long elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        CHECK(health.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(elapsed_ms < 250);
        slow_client.join();
        CHECK(slow_resp.find("{\"slow\":true}") != std::string::npos);
        server.stop();
    }
}

int main()
{
    test_parser();
    test_server();
    test_concurrent_connections();
    std::cout << (g_failures == 0 ? "OK" : "FAILED") << " (" << g_checks << " checks, "
              << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}

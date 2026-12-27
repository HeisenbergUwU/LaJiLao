#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace lajilao::http
{

    struct HttpRequest
    {
        std::string method;
        std::string target;
        std::string path;
        std::string query;
        std::unordered_map<std::string, std::string> headers;
        std::string body;
    };

    enum class HttpParseResult
    {
        Ok,
        Incomplete,
        Error
    };

    // Parses one HTTP/1.1 request from `raw`. `consumed` receives the number of bytes
    // belonging to the request. Header names are lower-cased.
    HttpParseResult parse_http_request(std::string_view raw, HttpRequest &out, size_t &consumed,
                                       size_t max_body_bytes = 16u * 1024u * 1024u);

    class ResponseWriter
    {
    public:
        explicit ResponseWriter(int fd);
        ~ResponseWriter();

        ResponseWriter(const ResponseWriter &) = delete;
        ResponseWriter &operator=(const ResponseWriter &) = delete;

        bool send_json(int status, const std::string &body);
        bool send_content(int status, const std::string &content_type,
                          const std::string &body);
        bool send_error(int status, const std::string &message);
        bool start_sse();
        bool write_sse(const std::string &json_payload);
        bool end_sse();
        bool ok() const { return ok_; }
        bool started() const { return started_; }
        bool peer_disconnected() const;

    private:
        int fd_;
        bool ok_ = true;
        bool started_ = false;
    };

    class HttpServer
    {
    public:
        using Handler = std::function<void(const HttpRequest &, ResponseWriter &)>;

        HttpServer(std::string host, uint16_t port, Handler handler);
        ~HttpServer();

        HttpServer(const HttpServer &) = delete;
        HttpServer &operator=(const HttpServer &) = delete;

        void start();
        void stop();
        uint16_t port() const { return port_; }

    private:
        void accept_loop();
        void handle_connection(int fd);
        void finish_connection(int fd);

        std::string host_;
        uint16_t port_ = 0;
        Handler handler_;
        int listen_fd_ = -1;
        std::atomic<bool> running_{false};
        std::thread accept_thread_;
        std::mutex conn_mutex_;
        std::condition_variable conn_cv_;
        std::set<int> client_fds_;
        int active_connections_ = 0;
    };

} // namespace lajilao::http

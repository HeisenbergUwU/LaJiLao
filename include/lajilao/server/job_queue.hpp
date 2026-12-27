#pragma once

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace lajilao::server
{

    // Single-worker FIFO queue. Jobs run serially on one background thread; an
    // exception from one job is reported to its error handler and never stops
    // the worker, so later jobs keep running.
    class SerialJobQueue
    {
    public:
        using Job = std::function<void()>;
        using ErrorHandler = std::function<void(std::exception_ptr)>;
        using CancelCheck = std::function<bool()>;

        SerialJobQueue() = default;
        ~SerialJobQueue() { stop(); }

        SerialJobQueue(const SerialJobQueue &) = delete;
        SerialJobQueue &operator=(const SerialJobQueue &) = delete;

        void start()
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (running_)
                return;
            stop_requested_ = false;
            running_ = true;
            worker_ = std::thread(&SerialJobQueue::worker_loop, this);
        }

        // Stops accepting new jobs, drains already-queued jobs, then joins.
        void stop()
        {
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (!running_)
                    return;
                stop_requested_ = true;
            }
            cv_.notify_all();
            if (worker_.joinable())
                worker_.join();
            std::lock_guard<std::mutex> lock(mu_);
            running_ = false;
        }

        bool running() const
        {
            std::lock_guard<std::mutex> lock(mu_);
            return running_ && !stop_requested_;
        }

        bool submit(Job job, ErrorHandler on_error = {}, CancelCheck cancelled = {})
        {
            if (!job)
                return false;
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (!running_ || stop_requested_)
                    return false;
                queue_.push_back(
                    Item{std::move(job), std::move(on_error), std::move(cancelled)});
            }
            cv_.notify_one();
            return true;
        }

        size_t pending() const
        {
            std::lock_guard<std::mutex> lock(mu_);
            return queue_.size();
        }

        // Drops queued (not yet running) jobs whose cancellation predicate is true.
        // Used when a client disconnects so waiting requests do not occupy queue slots.
        size_t remove_cancelled()
        {
            std::lock_guard<std::mutex> lock(mu_);
            const size_t before = queue_.size();
            queue_.erase(
                std::remove_if(queue_.begin(), queue_.end(),
                               [](const Item &item)
                               { return item.cancelled && item.cancelled(); }),
                queue_.end());
            return before - queue_.size();
        }

    private:
        struct Item
        {
            Job job;
            ErrorHandler on_error;
            CancelCheck cancelled;
        };

        void worker_loop()
        {
            std::unique_lock<std::mutex> lock(mu_);
            while (true)
            {
                cv_.wait(lock, [this]() { return stop_requested_ || !queue_.empty(); });
                if (queue_.empty())
                {
                    if (stop_requested_)
                        break;
                    continue;
                }
                Item item = std::move(queue_.front());
                queue_.pop_front();
                lock.unlock();
                try
                {
                    item.job();
                }
                catch (...)
                {
                    if (item.on_error)
                    {
                        try
                        {
                            item.on_error(std::current_exception());
                        }
                        catch (...)
                        {
                        }
                    }
                }
                lock.lock();
            }
        }

        mutable std::mutex mu_;
        std::condition_variable cv_;
        std::deque<Item> queue_;
        bool running_ = false;
        bool stop_requested_ = false;
        std::thread worker_;
    };

} // namespace lajilao::server

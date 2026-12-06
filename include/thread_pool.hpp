#ifndef FAST_SIMULATOR_THREAD_POOL_HDR
#define FAST_SIMULATOR_THREAD_POOL_HDR

#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

/**
 * @brief A fixed set of worker threads that run tasks from a queue.
 * We start the threads one time and use them again for each task. std::async can start a new thread for each task,
 * which is slow when we have many small tasks (for example, ER tracking of many small tries).
 * Do not submit a task that waits on another task of the same pool. This can lock all the workers.
 */
class ThreadPool {
    public:
    /**
     * @brief Starts the worker threads.
     * @param n_threads Number of worker threads. Must be > 0.
     */
    explicit ThreadPool(std::size_t n_threads) {
        if (n_threads == 0) {
            throw std::runtime_error("A thread pool needs at least one thread");
        }
        workers.reserve(n_threads);
        for (std::size_t i = 0; i < n_threads; i++) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    ThreadPool(ThreadPool const& other) = delete;
    ThreadPool& operator= (ThreadPool const& other) = delete;

    /**
     * @brief Finishes the tasks in the queue, then stops the worker threads.
     */
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            stopping = true;
        }
        queue_cv.notify_all();
        for (std::thread& t : workers) {
            t.join();
        }
    }

    /**
     * @brief Adds a task to the queue.
     * @param f The function to run.
     * @param args The arguments of the function. They are copied, so use std::cref for large read only arguments.
     * @return A future for the return value of the function.
     */
    template <typename F, typename... Args>
    auto submit(F&& f, Args&&... args) -> std::future<std::invoke_result_t<std::decay_t<F>, std::decay_t<Args>...>> {
        using return_type = std::invoke_result_t<std::decay_t<F>, std::decay_t<Args>...>;

        // std::function must be copyable, so we keep the packaged_task in a shared_ptr
        auto task = std::make_shared<std::packaged_task<return_type()>>(
            std::bind(std::forward<F>(f), std::forward<Args>(args)...)
        );
        std::future<return_type> result = task->get_future();
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            if (stopping) {
                throw std::runtime_error("Cannot submit a task to a thread pool that is stopping");
            }
            tasks.emplace([task]() { (*task)(); });
        }
        queue_cv.notify_one();
        return result;
    }

    /**
     * @brief Gets the number of worker threads.
     * @return Number of worker threads.
     */
    std::size_t size() const {
        return workers.size();
    }

    private:
    /**
     * @brief Each worker takes tasks from the queue until the pool stops and the queue is empty.
     */
    void worker_loop() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(queue_mutex);
                queue_cv.wait(lock, [this]() { return stopping || !tasks.empty(); });
                if (stopping && tasks.empty()) {
                    return;
                }
                task = std::move(tasks.front());
                tasks.pop();
            }
            // An exception in the task goes into its future, so the worker does not stop
            task();
        }
    }

    std::vector<std::thread> workers;                   // The worker threads
    std::queue<std::function<void()>> tasks;            // Tasks that wait for a worker
    std::mutex queue_mutex;                             // Protects tasks and stopping
    std::condition_variable queue_cv;                   // Wakes a worker when a task is added or the pool stops
    bool stopping = false;                              // True when the destructor runs
};

#endif // FAST_SIMULATOR_THREAD_POOL_HDR

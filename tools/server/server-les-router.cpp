#include "server-les-router.h"
#include "server-update.h"
#include "moemetal-version.h"
#include "server-models.h"

#include <cpp-httplib/httplib.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#ifndef _WIN32
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char ** environ;
#endif

namespace {
using namespace std::chrono_literals;

void require(bool valid, const std::string & message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

void check_keys(const json & value, const std::set<std::string> & allowed) {
    require(value.is_object(), "Expected a JSON object");
    for (const auto & item : value.items()) {
        require(allowed.count(item.key()), "Unknown configuration key: " + item.key());
    }
}

std::string scalar(const json & value, bool fraction = false) {
    require(value.is_string() || value.is_number_integer() || (fraction && value.is_number()),
        "Expected a string or integer");
    auto result = value.is_string() ? value.get<std::string>() : value.dump();
    require(!result.empty() && result.find('\0') == std::string::npos, "Empty value or embedded NUL");
    return result;
}

std::string resolve_path(const std::filesystem::path & base, const json & value) {
    require(value.is_string(), "File paths must be strings");
    return std::filesystem::absolute(base / scalar(value)).lexically_normal().string();
}

server_http_res_ptr reply(int status, const json & body) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data = body.dump();
    return res;
}

server_http_res_ptr error(int status, const std::string & message) {
    return reply(status, {{"error", {{"message", message},
            {"type", status >= 500 ? "server_error" : "invalid_request_error"}, {"code", status}}}});
}

std::filesystem::path conversations_folder() {
    const char * xdg = std::getenv("XDG_CACHE_HOME");
    const char * home = std::getenv("HOME");
    if (xdg && *xdg) return std::filesystem::path(xdg) / "moemetal/conversations";
    if (home && *home) return std::filesystem::path(home) / "Library/Caches/moemetal/conversations";
    return {};
}

std::string conversation_prefix(const std::string & model) { return std::to_string(std::hash<std::string>()(model)) + "-"; }

void remove_conversations(const std::filesystem::path & folder, const std::function<bool(const std::string &)> & unwanted) {
    std::error_code ec;
    std::vector<std::filesystem::path> old;
    for (std::filesystem::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
        if (unwanted(it->path().filename().string())) old.push_back(it->path());
    }
    for (const auto & path : old) std::filesystem::remove(path, ec);
}

#ifndef _WIN32
struct les_worker {
    pid_t pid = -1;
    int port = 0;
    std::string model;
    std::filesystem::path folder; // Of the saved conversations, empty when they are not saved.
    std::string saved;            // Name of the file of this model and its settings.
    bool used = false;            // Since it started. Otherwise it has nothing to save.

    bool running() {
        if (pid < 0) {
            return false;
        }
        int status;
        const auto result = waitpid(pid, &status, WNOHANG);
        if (result == 0 || (result < 0 && errno == EINTR)) {
            return true;
        }
        pid = -1;
        model.clear();
        return false;
    }

    // What the model keeps of the conversation goes to a file when the worker stops, and comes back when it starts again.
    // A failure costs only the time to read the conversation again.
    bool conversation(const std::string & action) {
        httplib::Client client("127.0.0.1", port);
        client.set_connection_timeout(1);
        client.set_read_timeout(action == "save" ? 3 : 20); // Saving waits for the end of a batch, and someone waits for the server to stop.
        const auto start = std::chrono::steady_clock::now();
        const auto response = client.Post("/slots/0?action=" + action, json{{"filename", saved}}.dump(), "application/json");
        const auto result = response && response->status == 200 ? json::parse(response->body, nullptr, false) : json();
        if (!result.is_object()) {
            std::cerr << "moemetal: conversation not " << action << "d, it will be read again\n";
            return false;
        }
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "moemetal: conversation " << action << "d, " << result.value(action == "save" ? "n_saved" : "n_restored", 0)
                  << " tokens in " << ms << " ms\n";
        return true;
    }

    // Name of the file: the model, then everything that may change what it computes. One conversation is kept per model.
    void find_saved(const std::string & name, const json & profile, const std::filesystem::path & base) {
        saved.clear();
        used = false;
        if (folder.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(folder, ec);
        std::filesystem::permissions(folder, std::filesystem::perms::owner_all, ec);
        if (ec) return;
        const std::filesystem::path file = resolve_path(base, profile.at("args").at("model"));
        const auto size = std::filesystem::file_size(file, ec);
        const auto date = int64_t(std::filesystem::last_write_time(file, ec).time_since_epoch().count());
        const auto prefix = conversation_prefix(name);
        saved = prefix + std::to_string(std::hash<std::string>()(
            profile.dump() + file.string() + std::to_string(size) + "/" + std::to_string(date) + MOEMETAL_VERSION));
        remove_conversations(folder, [&](const std::string & other) { return other.rfind(prefix, 0) == 0 && other != saved; });
    }

    void stop() {
        if (!running()) {
            return;
        }
        if (used && !saved.empty()) conversation("save");
        kill(pid, SIGTERM);
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (running() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(50ms);
        }
        if (pid > 0) {
            kill(pid, SIGKILL);
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
            pid = -1;
        }
        model.clear();
    }

    ~les_worker() { stop(); }

    void load(const std::string & binary, const std::string & name, const json & profile,
              const std::filesystem::path & base, int timeout, const std::function<bool()> & cancelled) {
        if (running() && model == name) {
            return;
        }
        stop();
        find_saved(name, profile, base);
        port = server_get_free_port();
        require(port > 0, "Cannot allocate a worker port");

        std::vector<std::string> args{binary, "--worker"};
        for (const auto & item : profile.at("args").items()) {
            if (item.key() == "no-mmap") {
                if (item.value().get<bool>()) {
                    args.push_back("--no-mmap");
                }
            } else {
                args.push_back("--" + item.key());
                args.push_back(item.key() == "model" || item.key() == "mmproj" || item.key() == "moe-experts"
                        ? resolve_path(base, item.value()) : scalar(item.value()));
            }
        }
        // With both set, fitting measures the memory, then gives up: it only delays the first answer.
        const auto set = [&](const char * key, long least) {
            const auto value = profile.at("args").find(key);
            if (value == profile.at("args").end()) return false;
            const auto text = scalar(*value); // Options of the command line come as text.
            char * end = nullptr;
            const long number = std::strtol(text.c_str(), &end, 10);
            return *end == 0 && number >= least;
        };
        if (set("n-gpu-layers", 0) && set("ctx-size", 1)) {
            args.insert(args.end(), {"--fit", "off"});
        }
        args.insert(args.end(), {"--host", "127.0.0.1", "--port", std::to_string(port), "--timeout", std::to_string(timeout)});
        if (!saved.empty()) args.insert(args.end(), {"--slot-save-path", folder.string()});

        // Environment belongs to the profile; shell-level tuning must not leak into it.
        std::map<std::string, std::string> env;
        for (char ** entry = environ; entry && *entry; ++entry) {
            const std::string value(*entry);
            const auto separator = value.find('=');
            const auto key = value.substr(0, separator);
            if (key.rfind("LLAMA_", 0) && key.rfind("GGML_", 0) && key.rfind("LES_", 0) && key.rfind("MB_", 0)) {
                env[key] = value.substr(separator + 1);
            }
        }
        if (profile.contains("env")) {
            for (const auto & item : profile.at("env").items()) {
                env[item.key()] = scalar(item.value(), item.key() == "LLAMA_MOE_CACHE_PRIOR");
            }
        }
        env.emplace("LLAMA_MOE_F_NOCACHE", "0");
        std::vector<std::string> environment;
        for (const auto & item : env) {
            environment.push_back(item.first + "=" + item.second);
        }
        std::vector<char *> argv, envp;
        for (auto & arg : args) { argv.push_back(arg.data()); }
        for (auto & value : environment) { envp.push_back(value.data()); }
        argv.push_back(nullptr);
        envp.push_back(nullptr);
        const int rc = posix_spawn(&pid, binary.c_str(), nullptr, nullptr, argv.data(), envp.data());
        if (rc) {
            pid = -1;
            throw std::runtime_error("Cannot start worker: " + std::string(std::strerror(rc)));
        }
        std::cerr << "moemetal: loading " << name << " (pid " << pid << ")\n";
        const auto deadline = std::chrono::steady_clock::now() + 600s;
        httplib::Client health("127.0.0.1", port);
        health.set_connection_timeout(1);
        health.set_read_timeout(1);
        while (!cancelled() && std::chrono::steady_clock::now() < deadline && running()) {
            auto response = health.Get("/health");
            if (response && response->status == 200) {
                std::error_code ec;
                if (!saved.empty() && std::filesystem::exists(folder / saved, ec)) {
                    const bool restored = conversation("restore");
                    // Used once: a damaged file must not stop the model again and again.
                    std::filesystem::remove(folder / saved, ec);
                    if (!restored) {
                        stop();
                        require(!ec, "Cannot remove " + (folder / saved).string());
                        return load(binary, name, profile, base, timeout, cancelled);
                    }
                    used = true; // The file is gone: without this, a stop before the next message would lose the conversation.
                }
                model = name;
                return;
            }
            std::this_thread::sleep_for(10ms);
        }
        stop();
        throw std::runtime_error("Worker failed to load model: " + name + " (see worker log)");
    }
};

// The exchange that a chat will continue from, once its answer is complete: the next message then finds it already read.
// Only streamed answers count. Chat applications also ask for titles or tags, without streaming, and nothing follows those.
struct chat_answer {
    json request;
    std::string text, line;
    bool finished = false;

    explicit chat_answer(const json & body) : request(body) {}

    static bool may_continue(const json & body) {
        const auto messages = body.find("messages");
        return body.value("stream", json(false)) == json(true) && body.value("cache_prompt", json(true)) == json(true) &&
            messages != body.end() && messages->is_array() && !messages->empty();
    }

    void add(const std::string & chunk) {
        for (const char c : chunk) {
            if (c != '\n') { line += c; continue; }
            const auto event = line.rfind("data:", 0) == 0 ? json::parse(line.substr(5), nullptr, false) : json();
            line.clear();
            if (!event.is_object() || !event.contains("choices") || !event["choices"].is_array() || event["choices"].empty()) continue;
            const auto & choice = event["choices"][0];
            if (!choice.is_object()) continue;
            const auto delta = choice.find("delta");
            if (delta != choice.end() && delta->is_object() && delta->contains("content") && (*delta)["content"].is_string()) {
                text += (*delta)["content"].get_ref<const std::string &>();
            }
            const auto reason = choice.value("finish_reason", json());
            finished = finished || reason == json("stop") || reason == json("length"); // Not after a call to a tool.
        }
    }

    // Null when there is nothing worth reading.
    json next_request() const {
        if (!finished || text.find_first_not_of(" \t\r\n") == std::string::npos) return nullptr;
        auto body = request;
        body["messages"].push_back({{"role", "assistant"}, {"content", text}});
        body["messages"].push_back({{"role", "user"}, {"content", ""}});
        for (const auto & key : {"stream_options", "max_completion_tokens", "n_predict"}) body.erase(key);
        body["stream"] = false;
        body["max_tokens"] = 0;
        return body;
    }

    // Whether a request goes on with the exchange of next_request(). That one ends with the answer, which the application may have
    // tidied up, and with an empty message. Other tools or template settings change the start of the prompt: nothing is shared then.
    static bool continues(const json & body, const json & read) {
        const auto messages = body.find("messages");
        if (messages == body.end() || !messages->is_array()) return false;
        for (const auto & key : {"model", "tools", "chat_template_kwargs", "reasoning_effort"}) {
            if (body.value(key, json()) != read.value(key, json())) return false;
        }
        const auto & known = read["messages"];
        if (messages->size() < known.size() || !std::equal(known.begin(), known.end() - 2, messages->begin())) return false;
        const auto & answer = (*messages)[known.size() - 2];
        return answer.is_object() && answer.value("role", json()) == json("assistant");
    }
};

void apply_overrides(json & config, int argc, char ** argv) {
    for (int i = 0; i < argc; i += 2) {
        require(i + 1 < argc, "Expected a value for " + std::string(argv[i]));
        const std::string key(argv[i]);
        if (key == "--port" || key == "--timeout") {
            config[key.substr(2)] = json::parse(argv[i + 1]);
            continue;
        }
        const std::map<std::string, std::string> env_options{
            {"--moe-protected-slots", "LLAMA_MOE_PROTECTED_SLOTS"},
            {"--moe-decode-window", "LLAMA_MOE_DECODE_WINDOW"}};
        require(key.size() > 2 && key.substr(0, 2) == "--", "Expected an option");
        for (auto & profile : config.at("models")) {
            const auto env = env_options.find(key);
            if (env != env_options.end()) profile["env"][env->second] = argv[i + 1];
            else if (key == "--no-mmap") profile["args"]["no-mmap"] = json::parse(argv[i + 1]);
            else profile["args"][key.substr(2)] = argv[i + 1];
        }
    }
}

void validate_config(const json & config, const std::filesystem::path & base, std::string & binary,
                     common_params & params, std::set<std::string> & aliases) {
    check_keys(config, {"binary", "host", "port", "timeout", "models", "check-updates", "read-ahead", "save-conversation", "free-memory-after", "load-on-startup"});
    for (const std::string key : {"check-updates", "read-ahead", "save-conversation"}) {
        require(!config.contains(key) || config.at(key).is_boolean(), key + " must be a boolean");
    }
    const auto free_after = config.value("free-memory-after", json(1));
    require(free_after.is_number_integer() && free_after > 0 && free_after <= 604800, "free-memory-after must be an integer in 1..604800 seconds");
    if (config.contains("binary")) binary = resolve_path(base, config.at("binary"));
    else {
#ifdef __APPLE__
        uint32_t size = 0;
        _NSGetExecutablePath(nullptr, &size);
        std::vector<char> path(size);
        require(_NSGetExecutablePath(path.data(), &size) == 0, "Cannot resolve executable");
        binary = std::filesystem::canonical(path.data()).string();
#else
        throw std::runtime_error("MoEMetal requires macOS");
#endif
    }
    require(access(binary.c_str(), X_OK) == 0, "Worker binary is not executable: " + binary);
    require(config.at("host").is_string(), "host must be a string");
    params.hostname = scalar(config.at("host"));
    require(params.hostname == "127.0.0.1" || params.hostname == "::1" || params.hostname == "localhost",
            "MoEMetal only accepts localhost addresses");
    require(config.at("port").is_number_integer(), "port must be an integer");
    require(config.at("port") > 0 && config.at("port") <= 65535, "port must be in 1..65535");
    params.port = config.at("port").get<int>();
    // httplib converts seconds to signed int milliseconds for poll().
    const auto timeout = config.value("timeout", json(600));
    require(timeout.is_number_integer() && timeout > 0 && timeout <= std::numeric_limits<int>::max() / 1000,
            "timeout must be an integer in 1..2147483 seconds");
    params.timeout_read = params.timeout_write = timeout.get<int>();
    const auto & models = config.at("models");
    require(models.is_object() && !models.empty(), "models must be a nonempty object");
    if (config.contains("load-on-startup")) {
        const auto & first = config.at("load-on-startup");
        require(first.is_string() && models.contains(first.get<std::string>()), "load-on-startup must be the name of a model");
    }
    const std::set<std::string> allowed_env{
        "LLAMA_GPU_KEEPALIVE", "LLAMA_MOE_DECODE_WINDOW", "LLAMA_MOE_LOOKAHEAD_PREFETCH",
        "LLAMA_MOE_PREFETCH_READ", "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH",
        "LLAMA_MOE_F_NOCACHE", "LLAMA_MOE_PREFILL_PIPELINE", "LLAMA_MOE_PROTECTED_SLOTS", "LLAMA_MOE_QUIET",
        "LLAMA_MOE_ROUTER_PREFETCH", "LLAMA_MOE_CACHE_PRIOR", "LLAMA_MOE_SPARSE_FFN", "LLAMA_MOE_LEND",
        "LLAMA_MOE_PROMPT_AHEAD", "LLAMA_MOE_PROMPT_SHARE"};
    for (const auto & entry : models.items()) {
        scalar(entry.key());
        check_keys(entry.value(), {"args", "env"});
        const auto & args = entry.value().at("args");
        const auto env = entry.value().value("env", json::object());
        check_keys(args, moemetal_model_options);
        check_keys(env, allowed_env);
        for (const std::string key : {"LLAMA_MOE_F_NOCACHE", "LLAMA_MOE_LEND"}) {
            if (!env.contains(key)) continue;
            const auto mode = scalar(env.at(key));
            require(mode == "0" || mode == "1", key + " must be 0 or 1");
        }
        if (env.contains("LLAMA_MOE_ROUTER_PREFETCH")) {
            const auto count = scalar(env.at("LLAMA_MOE_ROUTER_PREFETCH"));
            require(count.size() <= 2 && !count.empty() && count.find_first_not_of("0123456789") == std::string::npos &&
                std::stoi(count) <= 16, "LLAMA_MOE_ROUTER_PREFETCH must be an integer in 0..16");
        }
        for (const std::string key : {"LLAMA_MOE_PROMPT_AHEAD", "LLAMA_MOE_PROMPT_SHARE"}) {
            if (!env.contains(key)) continue;
            const auto count = scalar(env.at(key));
            require(count.size() <= 5 && !count.empty() && count.find_first_not_of("0123456789") == std::string::npos,
                key + " must be a number of tokens in 0..99999");
        }
        if (env.contains("LLAMA_MOE_CACHE_PRIOR")) {
            const auto bonus = scalar(env.at("LLAMA_MOE_CACHE_PRIOR"), true);
            char * end = nullptr;
            const double value = std::strtod(bonus.c_str(), &end);
            require(!bonus.empty() && !*end && value >= 0 && value <= 1, "LLAMA_MOE_CACHE_PRIOR must be a number in 0..1");
        }
        resolve_path(base, args.at("model"));
        if (args.contains("mmproj")) resolve_path(base, args.at("mmproj"));
        if (args.contains("moe-experts")) resolve_path(base, args.at("moe-experts"));
        if (!args.contains("moe-experts")) {
            for (const auto & key : {"moe-prefill-bank", "moe-decode-bank", "prefill-max-tokens"}) {
                require(!args.contains(key), std::string(key) + " requires moe-experts");
            }
            require(env.empty(), "Expert runtime environment settings require moe-experts");
        }
        require(args.at("alias").is_string(), "alias must be a string");
        const auto alias = scalar(args.at("alias"));
        require(alias == entry.key(), "alias must match its models key: " + entry.key());
        require(alias.find(',') == std::string::npos, "Each model configuration accepts one alias");
        for (const auto & arg : args.items()) {
            if (arg.key() == "no-mmap") {
                require(arg.value().is_boolean(), "no-mmap must be a boolean");
            } else {
                scalar(arg.value());
            }
        }
        if (args.contains("spec-type")) {
            require(moemetal_valid_spec_type(scalar(args.at("spec-type"))), "spec-type must be none or draft-mtp");
        }
        for (const auto & item : env.items()) { scalar(item.value(), item.key() == "LLAMA_MOE_CACHE_PRIOR"); }
        if (env.contains("LLAMA_MOE_PROTECTED_SLOTS") && scalar(env.at("LLAMA_MOE_PROTECTED_SLOTS")) != "0") {
            require(env.contains("LLAMA_MOE_DECODE_WINDOW") && scalar(env.at("LLAMA_MOE_DECODE_WINDOW")) == "12" &&
                    env.contains("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH") && scalar(env.at("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH")) == "3" &&
                    env.contains("LLAMA_MOE_LOOKAHEAD_PREFETCH") && scalar(env.at("LLAMA_MOE_LOOKAHEAD_PREFETCH")) == "1",
                    "Protected LRFU cache requires decode window 12 and enabled prefetch depth 3; set protected slots to 0 to disable it");
        }
        aliases.insert(alias);
    }
}
#endif
} // namespace

int run_les_router(const char * config_path, const volatile std::sig_atomic_t & stop_requested, int argc, char ** argv) {
#ifdef _WIN32
    (void) config_path;
    (void) stop_requested;
    std::cerr << "moemetal configuration router currently requires macOS or Linux\n";
    return 1;
#else
    bool validating_file = false;
    try {
        const auto base = std::filesystem::absolute(config_path).parent_path();
        std::ifstream input(config_path);
        require(input.good(), std::string("Cannot open configuration file: ") + config_path);
        validating_file = true;
        auto config = json::parse(input);
        std::string binary;
        common_params params;
        std::set<std::string> aliases;
        if (argc) {
            // Validate the saved file separately only when the overridden profile fails.
            auto overridden = config;
            try {
                apply_overrides(overridden, argc, argv);
                validate_config(overridden, base, binary, params, aliases);
                config = std::move(overridden);
            } catch (const std::exception &) {
                validating_file = true;
                validate_config(config, base, binary, params, aliases);
                validating_file = false;
                throw;
            }
        } else {
            validate_config(config, base, binary, params, aliases);
        }
        const auto & models = config.at("models");
        validating_file = false;
        std::mutex mutex;
        std::condition_variable cv;
        bool busy = false;
        les_worker worker;
        const bool save = config.value("save-conversation", false);
        const auto folder = conversations_folder();
        require(!save || !folder.empty(), "save-conversation needs a home folder");
        if (save) worker.folder = folder;
        // Set by a complete answer, taken by the thread below when nobody waits. Protected by the mutex, like the two others.
        const bool read_ahead = config.value("read-ahead", false);
        const std::chrono::seconds free_after(config.value("free-memory-after", 0)); // 0: never.
        json to_read, being_read;
        int restarts = 0;
        std::shared_ptr<httplib::Client> reading;
        server_http_context http;
        require(http.init(params), "HTTP initialization failed");
        http.get("/health", [](const server_http_req &) {
            return reply(200, {{"status", "ok"}});
        });
        http.get("/v1/models", [&aliases](const server_http_req &) {
            json data = json::array();
            for (const auto & alias : aliases) {
                data.push_back({{"id", alias}, {"object", "model"}, {"owned_by", "local"}, {"created", 0}});
            }
            return reply(200, {{"object", "list"}, {"data", data}});
        });
        // Returns why the model is not loaded, or nothing.
        const auto load_early = [&](const std::string & name, const std::function<bool()> & cancelled) -> std::string {
            std::unique_lock<std::mutex> lock(mutex);
            while (busy && !cancelled()) cv.wait_for(lock, 100ms);
            if (cancelled()) return "Request cancelled or server stopping";
            busy = true;
            lock.unlock();
            std::string failure;
            try {
                worker.load(binary, name, models.at(name), base, params.timeout_read, cancelled);
            } catch (const std::exception & e) {
                failure = e.what();
            }
            lock.lock();
            busy = false;
            cv.notify_all();
            return failure;
        };
        const auto infer = [&](const server_http_req & req) -> server_http_res_ptr {
            const auto body = json::parse(req.body, nullptr, false);
            if (!body.is_object() || !body.contains("model") || !body["model"].is_string()) {
                return error(400, "A JSON object with a string model field is required");
            }
            const auto name = body["model"].get<std::string>();
            if (!models.contains(name)) {
                return error(404, "Unknown model: " + name);
            }
            const auto messages = body.find("messages");
            if (req.path == "/v1/chat/completions" && messages != body.end() && messages->is_array()) {
                // Keep media retrieval on the client side of the localhost API.
                for (const auto & message : *messages) {
                    const auto content = message.find("content");
                    if (content == message.end() || !content->is_array()) { continue; }
                    for (const auto & part : *content) {
                        if (!part.contains("type") || part["type"] != "image_url") { continue; }
                        const auto image = part.find("image_url");
                        if (image == part.end() || !image->contains("url") || !(*image)["url"].is_string() ||
                            (*image)["url"].get_ref<const std::string &>().rfind("data:image/", 0) != 0) {
                            return error(400, "image_url.url must be a base64 data:image/ URL");
                        }
                    }
                }
            }
            const auto cancelled = [&req, &stop_requested] { return stop_requested || req.should_stop(); };
            std::unique_lock<std::mutex> lock(mutex);
            const bool chat = read_ahead && req.path == "/v1/chat/completions";
            const bool streamed = chat && chat_answer::may_continue(body);
            // A client that reads ahead by itself needs no help, and a new message makes the last exchange old.
            const bool replaced = streamed || (chat && body.value("max_tokens", json()) == json(0));
            if (replaced) to_read = nullptr;
            const auto unwanted = reading && !(chat && chat_answer::continues(body, being_read)) ? reading : nullptr;
            // Again after the title: the worker keeps one conversation at a time. But a stream of small requests must not stop it for ever.
            if (unwanted && !replaced && restarts++ < 2) to_read = being_read;
            while (busy && !cancelled()) {
                if (unwanted && unwanted == reading) unwanted->stop(); // Has no effect until the connection is open.
                cv.wait_for(lock, 100ms);
            }
            if (cancelled()) { return error(503, "Request cancelled or server stopping"); }
            busy = true;
            // The lease survives until the complete HTTP response, including SSE, is released.
            const auto lease = std::shared_ptr<void>(nullptr, [&](void *) {
                std::lock_guard<std::mutex> guard(mutex);
                busy = false;
                cv.notify_all();
            });
            lock.unlock();
            try {
                worker.load(binary, name, models.at(name), base, params.timeout_read, cancelled);
                worker.used = true;
                auto proxy = std::make_unique<server_http_proxy>("POST", "http", "127.0.0.1", worker.port,
                        req.path, req.headers, req.body, req.files, cancelled, params.timeout_read, params.timeout_write);
                const auto answer = streamed ? std::make_shared<chat_answer>(body) : nullptr;
                proxy->next = [&, next = std::move(proxy->next), lease, answer](std::string & output) {
                    const bool more = next(output);
                    if (answer) {
                        answer->add(output);
                        if (!more) {
                            std::lock_guard<std::mutex> guard(mutex);
                            to_read = answer->next_request();
                            restarts = 0;
                        }
                    }
                    return more;
                };
                return proxy;
            } catch (const std::exception & e) {
                return error(503, e.what());
            }
        };
        // Loads a model before its first message, while the person types it. Path of llama.cpp, but this one answers when the model is ready.
        http.post("/models/load", [&](const server_http_req & req) -> server_http_res_ptr {
            const auto body = json::parse(req.body, nullptr, false);
            const auto name = body.is_object() ? body.value("model", json()) : json();
            if (!name.is_string()) return error(400, "A JSON object with a string model field is required");
            if (!models.contains(name.get<std::string>())) return error(404, "Unknown model: " + name.get<std::string>());
            const auto cancelled = [&req, &stop_requested] { return stop_requested || req.should_stop(); };
            const auto failure = load_early(name, cancelled);
            return failure.empty() ? reply(200, {{"success", true}}) : error(503, failure);
        });
        http.post("/v1/chat/completions", infer);
        http.post("/v1/completions", infer);
        require(http.start(), "HTTP startup failed");
        // Without the option, or the model, nothing of an old conversation stays on the disk. Once the port is ours: not if another server runs.
        if (!folder.empty()) remove_conversations(folder, [&](const std::string & name) {
            return !save || std::none_of(aliases.begin(), aliases.end(), [&](const auto & alias) { return name.rfind(conversation_prefix(alias), 0) == 0; });
        });
        http.is_ready.store(true);
        std::cerr << "moemetal: version " << MOEMETAL_VERSION << '\n';
        if (isatty(STDERR_FILENO)) {
            const char * term = std::getenv("TERM");
            const bool color = !std::getenv("NO_COLOR") && (!term || std::strcmp(term, "dumb") != 0);
            std::cerr << "\n" << (color ? "\033[1;32m" : "") << "✓  MoEMetal is ready!"
                      << (color ? "\033[0m" : "") << "\n\n"
                      << "   Local API   " << http.listening_address << "/v1\n";
            for (const auto & alias : aliases) std::cerr << "   Model       " << alias << '\n';
            std::cerr << "\n   Press Ctrl-C to stop.\n\n";
        } else {
            std::cerr << "moemetal: Ready. Listening on " << http.listening_address << "/v1 with";
            for (const auto & alias : aliases) std::cerr << " " << alias;
            std::cerr << "\n";
        }
        std::thread reader;
        const auto first = config.value("load-on-startup", std::string());
        if (read_ahead || free_after > 0s || !first.empty()) reader = std::thread([&] {
            if (!first.empty()) {
                const auto failure = load_early(first, [&] { return bool(stop_requested); });
                if (!failure.empty() && !stop_requested) std::cerr << "moemetal: " << failure << "\n";
            }
            std::unique_lock<std::mutex> lock(mutex);
            auto quiet = std::chrono::steady_clock::now();
            while (!stop_requested) {
                cv.wait_for(lock, 100ms);
                const auto now = std::chrono::steady_clock::now();
                if (busy) quiet = now;
                // Applications ask for a title just after the answer. Let it go first.
                if (stop_requested || busy || now - quiet < 300ms) continue;
                if (!to_read.is_object()) {
                    if (free_after == 0s || now - quiet < free_after || !worker.running()) continue;
                    // The next message waits for the end of this, then loads the model again.
                    busy = true;
                    lock.unlock();
                    std::cerr << "moemetal: no message for " << free_after.count() << " s, giving the memory back\n";
                    worker.stop();
                    lock.lock();
                    busy = false;
                    cv.notify_all();
                    continue;
                }
                busy = true;
                being_read = std::move(to_read);
                to_read = nullptr;
                if (worker.running() && worker.model == being_read["model"]) {
                    reading = std::make_shared<httplib::Client>("127.0.0.1", worker.port);
                    reading->set_read_timeout(params.timeout_read);
                    const auto client = reading;
                    const auto body = being_read.dump();
                    lock.unlock();
                    client->Post("/v1/chat/completions", body, "application/json"); // Only a head start is lost if this fails.
                    lock.lock();
                    reading.reset();
                }
                being_read = nullptr;
                busy = false;
                cv.notify_all();
            }
        });
        moemetal_update::checker updates(config.value("check-updates", true));
        while (!stop_requested) { std::this_thread::sleep_for(100ms); }
        http.stop();
        {
            std::unique_lock<std::mutex> lock(mutex);
            while (busy) {
                if (reading) reading->stop();
                cv.wait_for(lock, 100ms);
            }
        }
        if (reader.joinable()) reader.join();
        worker.stop();
        if (http.thread.joinable()) { http.thread.join(); }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "moemetal: " << (validating_file ? std::string(config_path) + ": " : "") << e.what() << '\n';
        return validating_file ? invalid_router_config : 1;
    }
#endif
}

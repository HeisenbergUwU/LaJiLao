#pragma once

#include "lajilao/server/model_config.hpp"

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lajilao::server
{

    // Holds at most one loaded model. Switching destroys the current model before
    // invoking the factory so peak VRAM does not include two models.
    template <typename T>
    class ModelCache
    {
    public:
        using Factory = std::function<std::unique_ptr<T>(const ModelSpec &)>;

        ModelCache(std::vector<ModelSpec> specs, Factory factory)
            : specs_(std::move(specs)), factory_(std::move(factory))
        {
            if (!factory_)
                throw std::invalid_argument("ModelCache: factory must not be empty");
        }

        bool contains(const std::string &name) const
        {
            for (const auto &spec : specs_)
            {
                if (spec.name == name)
                    return true;
            }
            return false;
        }

        const ModelSpec &spec(const std::string &name) const
        {
            for (const auto &spec : specs_)
            {
                if (spec.name == name)
                    return spec;
            }
            throw std::invalid_argument("unknown model: '" + name + "'");
        }

        void ensure_loaded(const std::string &name)
        {
            const ModelSpec &target = spec(name); // validate before unloading
            if (model_ && loaded_name_ == name)
                return;

            model_.reset();
            loaded_name_.clear();
            std::unique_ptr<T> loaded = factory_(target);
            if (!loaded)
                throw std::runtime_error("model factory returned null for '" + name + "'");
            model_ = std::move(loaded);
            loaded_name_ = name;
        }

        const std::string &loaded_name() const { return loaded_name_; }
        T *get() { return model_.get(); }
        const T *get() const { return model_.get(); }
        const std::vector<ModelSpec> &specs() const { return specs_; }

    private:
        std::vector<ModelSpec> specs_;
        Factory factory_;
        std::unique_ptr<T> model_;
        std::string loaded_name_;
    };

} // namespace lajilao::server

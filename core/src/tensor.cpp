#include "tensednet/tensor.h"
#include <stdexcept>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <sstream>
#include <algorithm>
#include <unordered_set>
#include <functional>

namespace tensednet {
    
    static int64_t numel_from_shape(const std::vector<int64_t>& shape) {
        int64_t n = 1;
        for (auto d : shape) {
            if (d <= 0) throw std::invalid_argument("Shape dimensions must be positive.");
            n *= d;
        }
        return n;
    }

    // ----- constructor -----

    static std::shared_ptr<TensorImpl> make_impl(std::vector<int64_t> shape, bool requires_grad) {
        auto impl = std::make_shared<TensorImpl>();
        int64_t n = numel_from_shape(shape);
        impl->storage = std::make_shared<Storage>(n);
        impl->offset = 0;
        impl->shape = std::move(shape);
        impl->strides = contiguous_strides(impl->shape);
        impl->requires_grad = requires_grad;
        return impl;
    }
    
    Tensor::Tensor() : impl(std::make_shared<TensorImpl>()) {}
     
    Tensor::Tensor(std::vector<float> data, std::vector<int64_t> shape, bool requires_grad) {
        int64_t expected = numel_from_shape(shape);
        if ((int64_t)data.size() != expected) {
            throw std::invalid_argument(
                "Data size does not match shape. Expected " + std::to_string(expected) +
                " elements, got " + std::to_string(data.size()));
        }
        impl = make_impl(shape, requires_grad);
        std::copy(data.begin(), data.end(), impl->storage->ptr.get());
    }
     
    Tensor Tensor::zeros(const std::vector<int64_t>& shape, bool requires_grad) {
        // make_impl alr init with zeros
        Tensor t;
        t.impl = make_impl(shape, requires_grad);
        return t;
    }
     
    Tensor Tensor::ones(const std::vector<int64_t>& shape, bool requires_grad) {
        Tensor t;
        t.impl = make_impl(shape, requires_grad);
        std::fill(t.data_ptr(), t.data_ptr() + t.numel(), 1.0f);
        return t;
    }
     
    Tensor Tensor::rand(const std::vector<int64_t>& shape, bool requires_grad) {
        Tensor t;
        t.impl = make_impl(shape, requires_grad);
        float* p = t.data_ptr();
        for (int64_t i = 0; i < t.numel(); ++i)
            p[i] = static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX);
        return t;
    }
     
    Tensor Tensor::from_scalar(float value, bool requires_grad) {
        Tensor t;
        t.impl = make_impl({}, requires_grad);
        t.data_ptr()[0] = value;
        return t;
    }

    Tensor Tensor::from_blob(float* raw, std::vector<int64_t> shape,
                              std::function<void(float*)> deleter, bool requires_grad) {
        Tensor t;
        t.impl = std::make_shared<TensorImpl>();
        int64_t n = numel_from_shape(shape);
        t.impl->storage = std::make_shared<Storage>(raw, n, std::move(deleter));
        t.impl->offset = 0;
        t.impl->shape = std::move(shape);
        t.impl->strides = contiguous_strides(t.impl->shape);
        t.impl->requires_grad = requires_grad;
        return t;
    }

    // ----- element access -----
     
    float* Tensor::grad_ptr() {
        if (!impl->grad_storage) {
            impl->grad_storage = std::make_shared<Storage>(numel());
        }
        return impl->grad_storage->ptr.get();
    }
     
    std::vector<float> Tensor::data() const {
        const float* p = data_ptr();
        return std::vector<float>(p, p + numel());
    }
     
    std::vector<float> Tensor::grad() const {
        if (!impl->grad_storage) return std::vector<float>(numel(), 0.0f);
        float* p = impl->grad_storage->ptr.get();
        return std::vector<float>(p, p + numel());
    }

    // ----- metadata -----

    int64_t Tensor::numel() const {
        return numel_from_shape(impl->shape);
    }

    std::string Tensor::shape_str() const {
        std::ostringstream ss;
        ss << "(";
        for (size_t i = 0; i < impl->shape.size(); ++i) {
            ss << impl->shape[i];
            if (i + 1 < impl->shape.size()) ss << ", ";
        }
        ss << ")";
        return ss.str();
    }

    // ----- help ahh funcs -----

    static void accumulate_grad(const std::shared_ptr<TensorImpl>& node, const float* contrib, int64_t count) {
        if (!node->grad_storage) node->grad_storage = std::make_shared<Storage>(count);
        float* g = node->grad_storage->ptr.get();
        for (int64_t i = 0; i < count; ++i) g[i] += contrib[i];
    }
     
    static int64_t numel_of(const TensorImpl* t) { return numel_from_shape(t->shape); }

    // ----- broadcasting stuff -----

    static std::vector<int64_t> pad_left(const std::vector<int64_t>& shape, size_t rank) {
        // (3,) -> (1, 3) n so on
        std::vector<int64_t> out(rank - shape.size(), 1);
        out.insert(out.end(), shape.begin(), shape.end());
        return out;
    }

    static std::vector<int64_t> broadcast_shapes(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
        size_t rank = std::max(a.size(), b.size());
        auto pa = pad_left(a, rank), pb = pad_left(b, rank);
        std::vector<int64_t> out(rank);
        for (size_t i = 0; i < rank; ++i) {
            if (pa[i] != pb[i] && pa[i] != 1 && pb[i] != 1)
                throw std::runtime_error("Shapes can't be broadcasted, they just don't get along");
            out[i] = std::max(pa[i], pb[i]);
        }
        return out;
    }

    // strides for reading a small tensor as if it had out_shape
    // stretched dims get stride 0 so we keep reading the same element
    static std::vector<int64_t> broadcast_batch_strides(const std::vector<int64_t>& small_shape, const std::vector<int64_t>& out_shape) {
        auto padded = pad_left(small_shape, out_shape.size());
        auto strides = contiguous_strides(padded);
        for (size_t i = 0; i < padded.size(); ++i)
            if (padded[i] == 1) strides[i] = 0;
        return strides;
    }

    // for every element in the output, which element of the input do we read
    static std::vector<int64_t> broadcast_index(const std::vector<int64_t>& small_shape, const std::vector<int64_t>& out_shape) {
        auto strides = broadcast_batch_strides(small_shape, out_shape);
        auto out_strides = contiguous_strides(out_shape);
        std::vector<int64_t> index(numel_from_shape(out_shape), 0);
        for (size_t i = 0; i < index.size(); ++i)
            for (size_t d = 0; d < out_shape.size(); ++d)
                index[i] += ((int64_t)i / out_strides[d]) % out_shape[d] * strides[d];
        return index;
    }

    // ----- eleement-wsie operations -----

    // +, - n * are the same thing wearing different hats, so one func does all of them
    // f is the op, da n db are the local derivatives wrt a n b
    template <typename F, typename DA, typename DB>
    static Tensor binary_op(const Tensor& x, const Tensor& y, F f, DA da, DB db) {
        auto shape = broadcast_shapes(x.shape(), y.shape());
        auto ia = broadcast_index(x.shape(), shape);
        auto ib = broadcast_index(y.shape(), shape);

        Tensor out;
        out.impl = make_impl(shape, x.requires_grad() || y.requires_grad());
        const float* a_p = x.data_ptr();
        const float* b_p = y.data_ptr();
        float* o_p = out.data_ptr();
        int64_t n = out.numel();
        for (int64_t i = 0; i < n; ++i) o_p[i] = f(a_p[ia[i]], b_p[ib[i]]);

        if (out.requires_grad()) {
            auto a = x.impl, b = y.impl;
            // raw pointer on purpose, o owns this lambda so a shared_ptr here would never die (memory leak arc)
            TensorImpl* o = out.impl.get();
            o->parents = {a, b};
            o->backward_fn = [a, b, o, ia, ib, da, db]() {
                const float* og = o->grad_storage->ptr.get();
                const float* ad = a->storage->ptr.get() + a->offset;
                const float* bd = b->storage->ptr.get() + b->offset;
                int64_t n = (int64_t)ia.size();
                // if something was broadcasted its grads pile up in the same slot
                if (a->requires_grad) {
                    std::vector<float> contrib(numel_from_shape(a->shape), 0.0f);
                    for (int64_t i = 0; i < n; ++i) contrib[ia[i]] += og[i] * da(ad[ia[i]], bd[ib[i]]);
                    accumulate_grad(a, contrib.data(), (int64_t)contrib.size());
                }
                if (b->requires_grad) {
                    std::vector<float> contrib(numel_from_shape(b->shape), 0.0f);
                    for (int64_t i = 0; i < n; ++i) contrib[ib[i]] += og[i] * db(ad[ia[i]], bd[ib[i]]);
                    accumulate_grad(b, contrib.data(), (int64_t)contrib.size());
                }
            };
        }
        return out;
    }

    Tensor Tensor::operator+(const Tensor& other) const {
        return binary_op(*this, other,
            [](float a, float b) { return a + b; },
            [](float, float) { return 1.0f; },   // d(a+b)/da = 1
            [](float, float) { return 1.0f; });  // d(a+b)/db = 1
    }

    Tensor Tensor::operator-(const Tensor& other) const {
        return binary_op(*this, other,
            [](float a, float b) { return a - b; },
            [](float, float) { return 1.0f; },   // d(a-b)/da = 1
            [](float, float) { return -1.0f; }); // d(a-b)/db = -1
    }

    Tensor Tensor::operator*(const Tensor& other) const {
        return binary_op(*this, other,
            [](float a, float b) { return a * b; },
            [](float, float b) { return b; },    // d(ab)/da = b
            [](float a, float) { return a; });   // d(ab)/db = a
    }

    // ---- matrix multiplication -----

    static void matmul_2d(const float* A, const float* B, float* O, int64_t M, int64_t K, int64_t N) {
        std::fill(O, O + M * N, 0.0f);
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k) {
                float a_ik = A[i * K + k];
                for (int64_t j = 0; j < N; ++j)
                    O[i * N + j] += a_ik * B[k * N + j];
            }
    }
    static std::vector<float> transpose_2d(const float* A, int64_t M, int64_t N) {
        std::vector<float> T(M * N);
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < N; ++j)
                T[j * M + i] = A[i * N + j];
        return T;
    }

    Tensor Tensor::matmul(const Tensor& other) const {
        if (ndim() < 2 || other.ndim() < 2)
            throw std::runtime_error("matmul needs atleast 2d tensors, got " + shape_str() + " n " + other.shape_str());

        int64_t M = shape()[ndim() - 2], K = shape()[ndim() - 1];
        int64_t N = other.shape()[other.ndim() - 1];
        if (other.shape()[other.ndim() - 2] != K)
            throw std::runtime_error("Shape mismatch for matmul: " + shape_str() + " vs " + other.shape_str());

        // everything before the last 2 dims is batch stuff
        std::vector<int64_t> a_batch(shape().begin(), shape().end() - 2);
        std::vector<int64_t> b_batch(other.shape().begin(), other.shape().end() - 2);
        auto batch = broadcast_shapes(a_batch, b_batch);
        auto ia = broadcast_index(a_batch, batch);
        auto ib = broadcast_index(b_batch, batch);

        auto out_shape = batch;
        out_shape.push_back(M);
        out_shape.push_back(N);

        Tensor out;
        out.impl = make_impl(out_shape, requires_grad() || other.requires_grad());
        for (size_t t = 0; t < ia.size(); ++t)
            matmul_2d(data_ptr() + ia[t] * M * K, other.data_ptr() + ib[t] * K * N,
                      out.data_ptr() + t * M * N, M, K, N);

        if (out.requires_grad()) {
            auto a = impl, b = other.impl;
            TensorImpl* o = out.impl.get();
            o->parents = {a, b};
            o->backward_fn = [a, b, o, ia, ib, M, K, N]() {
                const float* og = o->grad_storage->ptr.get();
                const float* ad = a->storage->ptr.get() + a->offset;
                const float* bd = b->storage->ptr.get() + b->offset;
                std::vector<float> ga(numel_from_shape(a->shape), 0.0f);
                std::vector<float> gb(numel_from_shape(b->shape), 0.0f);
                std::vector<float> tmp_a(M * K), tmp_b(K * N);

                for (size_t t = 0; t < ia.size(); ++t) {
                    const float* G = og + t * M * N;
                    // dA = G @ B^T
                    auto Bt = transpose_2d(bd + ib[t] * K * N, K, N);
                    matmul_2d(G, Bt.data(), tmp_a.data(), M, N, K);
                    for (int64_t i = 0; i < M * K; ++i) ga[ia[t] * M * K + i] += tmp_a[i];
                    // dB = A^T @ G
                    auto At = transpose_2d(ad + ia[t] * M * K, M, K);
                    matmul_2d(At.data(), G, tmp_b.data(), K, M, N);
                    for (int64_t i = 0; i < K * N; ++i) gb[ib[t] * K * N + i] += tmp_b[i];
                }
                if (a->requires_grad) accumulate_grad(a, ga.data(), (int64_t)ga.size());
                if (b->requires_grad) accumulate_grad(b, gb.data(), (int64_t)gb.size());
            };
        }
        return out;
    }
    
    // ----- relu -----

    Tensor Tensor::relu() const {
        Tensor out;
        out.impl = make_impl(impl->shape, impl->requires_grad);
        const float* a_p = data_ptr();
        float* o_p = out.data_ptr();
        int64_t n = numel();
        for (int64_t i = 0; i < n; ++i) o_p[i] = std::max(0.0f, a_p[i]);
     
        if (out.impl->requires_grad) {
            auto a = impl;
            TensorImpl* o = out.impl.get();
            o->parents = {a};
            o->backward_fn = [a, o]() {
                int64_t n = numel_of(o);
                const float* og = o->grad_storage->ptr.get();
                const float* ad = a->storage->ptr.get() + a->offset;
                std::vector<float> contrib(n);
                for (int64_t i = 0; i < n; ++i) contrib[i] = (ad[i] > 0.0f) ? og[i] : 0.0f;
                accumulate_grad(a, contrib.data(), n);
            };
        }
        return out;
    }

    // ----- mean n sum op -----

    Tensor Tensor::sum() const {
        const float* a_p = data_ptr();
        int64_t n = numel();
        float total = std::accumulate(a_p, a_p + n, 0.0f);
     
        Tensor out;
        out.impl = make_impl({}, impl->requires_grad);
        out.data_ptr()[0] = total;
     
        if (out.impl->requires_grad) {
            auto a = impl;
            TensorImpl* o = out.impl.get();
            o->parents = {a};
            o->backward_fn = [a, o]() {
                float g = o->grad_storage->ptr.get()[0];
                std::vector<float> contrib(numel_of(a.get()), g); // d(sum)/da_i = 1
                accumulate_grad(a, contrib.data(), (int64_t)contrib.size());
            };
        }
        return out;
    }

    Tensor Tensor::mean() const {
        int64_t n = numel();
        const float* a_p = data_ptr();
        float total = std::accumulate(a_p, a_p + n, 0.0f);
     
        Tensor out;
        out.impl = make_impl({}, impl->requires_grad);
        out.data_ptr()[0] = total / (float)n;
     
        if (out.impl->requires_grad) {
            auto a = impl;
            TensorImpl* o = out.impl.get();
            o->parents = {a};
            o->backward_fn = [a, o, n]() {
                float g = o->grad_storage->ptr.get()[0];
                std::vector<float> contrib(numel_of(a.get()), g / (float)n); // d(mean)/da_i = 1/n
                accumulate_grad(a, contrib.data(), (int64_t)contrib.size());
            };
        }
        return out;
    }

    // ----- backward / zero_grad impl -----

    void Tensor::add_(const std::vector<float>& delta, float alpha) {
        if ((int64_t)delta.size() != numel())
            throw std::invalid_argument("add_ got " + std::to_string(delta.size()) + " values for shape " + shape_str());
        float* p = data_ptr();
        for (size_t i = 0; i < delta.size(); ++i) p[i] += alpha * delta[i];
    }

    void Tensor::backward() {
        if (!impl->requires_grad)
            throw std::runtime_error("backward() on a tensor that doesn't require grad, nothing to do here");
        if (numel() != 1)
            throw std::runtime_error("backward() only works on a scalar loss, got " + shape_str());

        // build the grpah in topological order using dfs
        // this makes sure that before a node's backward_fn runs
        // every node that depnds on it has alr been added to node->grad
        std::vector<TensorImpl*> topo;
        std::unordered_set<TensorImpl*> visited;
     
        std::function<void(const std::shared_ptr<TensorImpl>&)> build =
            [&](const std::shared_ptr<TensorImpl>& t) {
                if (!t || visited.count(t.get())) return;
                visited.insert(t.get());
                for (auto& p : t->parents) build(p);
                topo.push_back(t.get());
            };
        build(impl);
     
        // wipe old grads of the in-between nodes, otherwise calling backward() twice double counts them
        // leafs keep theirs, thats what zero_grad is for
        for (auto* node : topo)
            if (node->backward_fn) node->grad_storage.reset();

        // start this tensor's grad with 1s (dL/dL = 1)
        impl->grad_storage = std::make_shared<Storage>(numel());
        std::fill(impl->grad_storage->ptr.get(), impl->grad_storage->ptr.get() + numel(), 1.0f);
     
        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            if ((*it)->backward_fn) (*it)->backward_fn();
        }
    }
     
    void Tensor::zero_grad() {
        impl->grad_storage.reset();
    }
}

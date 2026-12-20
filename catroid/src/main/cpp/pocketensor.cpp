#ifndef POCKETENSOR_HOST_TEST
#include <jni.h>
#include <android/log.h>
#endif
#include <map>
#include <string>
#include <mutex>
#include <vector>
#include <numeric>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <cstring>
#include <random>
#include <memory>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <cstdio>

static bool checked_shape_size(const std::vector<int>& shape, int& size) {
    if (shape.empty()) return false;
    size = 1;
    for (int dim : shape) {
        if (dim <= 0 || size > std::numeric_limits<int>::max() / dim) return false;
        size *= dim;
    }
    return true;
}

static void tensor_error(const char* operation, const char* reason) {
#ifndef POCKETENSOR_HOST_TEST
    __android_log_print(ANDROID_LOG_WARN, "PocketTensor", "%s: %s", operation, reason);
#else
    std::fprintf(stderr, "PocketTensor %s: %s\n", operation, reason);
#endif
}

struct CatroidTensor {
    std::string name;
    std::vector<int> shape;
    std::vector<float> data;
    std::vector<float> grad;
    int total_size;
    bool trainable;
    bool parameter;

    CatroidTensor(std::vector<int> s, float val, bool train, std::string n = "", bool param = false)
            : name(n), shape(s), trainable(train), parameter(train && param) {
        if (!checked_shape_size(shape, total_size)) throw std::invalid_argument("Invalid or overflowing tensor shape");
        data.assign(total_size, val);
        if (trainable) grad.assign(total_size, 0.0f);
    }

    void zero_grad() {
        std::fill(grad.begin(), grad.end(), 0.0f);
    }
};

struct OpNode {
    std::string op_type;
    std::shared_ptr<CatroidTensor> input_a;
    std::shared_ptr<CatroidTensor> input_b;
    std::shared_ptr<CatroidTensor> output;
    std::vector<int> meta_data;
};

struct AdamState {
    std::vector<float> m;
    std::vector<float> v;
    int t = 0;
};

static std::map<std::string, AdamState> g_AdamStates;
static std::map<std::string, std::shared_ptr<CatroidTensor>> g_Tensors;
static std::vector<OpNode> g_Tape;
static std::mutex g_MnnMutex;
static std::mt19937 rng(std::random_device{}());
static bool g_IsTraining = false;

void init_xavier(std::vector<float>& data, int fan_in, int fan_out) {
    float limit = std::sqrt(6.0f / (static_cast<float>(fan_in) + fan_out));
    std::uniform_real_distribution<float> dist(-limit, limit);
    for (float &v : data) v = dist(rng);
}

void init_he(std::vector<float>& data, int fan_in) {
    float std_dev = sqrt(2.0f / fan_in);
    std::normal_distribution<float> dist(0.0f, std_dev);
    for (float &v : data) v = dist(rng);
}

void kernel_add_forward(const std::shared_ptr<CatroidTensor>& A, const std::shared_ptr<CatroidTensor>& B, std::shared_ptr<CatroidTensor>& C) {
    for (int i = 0; i < A->total_size; ++i) C->data[i] = A->data[i] + B->data[i % B->total_size];
}
void kernel_add_backward(OpNode& node) {
    if (node.input_a->trainable) for (int i = 0; i < node.output->total_size; ++i) node.input_a->grad[i] += node.output->grad[i];
    if (node.input_b->trainable) for (int i = 0; i < node.output->total_size; ++i) node.input_b->grad[i % node.input_b->total_size] += node.output->grad[i];
}

void kernel_sub_forward(const std::shared_ptr<CatroidTensor>& A, const std::shared_ptr<CatroidTensor>& B, std::shared_ptr<CatroidTensor>& C) {
    for (int i = 0; i < A->total_size; ++i) C->data[i] = A->data[i] - B->data[i % B->total_size];
}
void kernel_sub_backward(OpNode& node) {
    if (node.input_a->trainable) for (int i = 0; i < node.output->total_size; ++i) node.input_a->grad[i] += node.output->grad[i];
    if (node.input_b->trainable) for (int i = 0; i < node.output->total_size; ++i) node.input_b->grad[i % node.input_b->total_size] -= node.output->grad[i];
}

void kernel_mul_forward(const std::shared_ptr<CatroidTensor>& A, const std::shared_ptr<CatroidTensor>& B, std::shared_ptr<CatroidTensor>& C) {
    for (int i = 0; i < A->total_size; ++i) C->data[i] = A->data[i] * B->data[i % B->total_size];
}
void kernel_mul_backward(OpNode& node) {
    if (node.input_a->trainable) for (int i = 0; i < node.output->total_size; ++i) node.input_a->grad[i] += node.output->grad[i] * node.input_b->data[i % node.input_b->total_size];
    if (node.input_b->trainable) for (int i = 0; i < node.output->total_size; ++i) node.input_b->grad[i % node.input_b->total_size] += node.output->grad[i] * node.input_a->data[i];
}

// Matmul promotes vectors to row/column matrices and broadcasts leading batch axes.
struct MatmulPlan {
    int m, k, n;
    int a_batch_rank, b_batch_rank;
    int batches = 1;
    std::vector<int> batch_shape;
    std::vector<int> output_shape;

    bool initialize(const std::vector<int>& a, const std::vector<int>& b) {
        int size;
        if (!checked_shape_size(a, size) || !checked_shape_size(b, size)) return false;
        bool av = a.size() == 1, bv = b.size() == 1;
        m = av ? 1 : a[a.size() - 2];
        k = a.back();
        n = bv ? 1 : b.back();
        if (k != (bv ? b[0] : b[b.size() - 2])) return false;

        a_batch_rank = av ? 0 : static_cast<int>(a.size()) - 2;
        b_batch_rank = bv ? 0 : static_cast<int>(b.size()) - 2;
        int rank = std::max(a_batch_rank, b_batch_rank);
        batch_shape.assign(rank, 1);
        for (int i = 0; i < rank; ++i) {
            int ai = i - (rank - a_batch_rank), bi = i - (rank - b_batch_rank);
            int ad = ai < 0 ? 1 : a[ai], bd = bi < 0 ? 1 : b[bi];
            if (ad != bd && ad != 1 && bd != 1) return false;
            batch_shape[i] = std::max(ad, bd);
        }
        output_shape = batch_shape;
        if (!av) output_shape.push_back(m);
        if (!bv) output_shape.push_back(n);
        if (output_shape.empty()) output_shape.push_back(1); // PocketTensor scalar convention
        if (!checked_shape_size(output_shape, size)) return false;
        batches = size / m / n;
        return true;
    }

    void offsets(int batch, const std::vector<int>& a, const std::vector<int>& b,
                 int& a_offset, int& b_offset) const {
        int a_stride = m * k, b_stride = k * n;
        a_offset = b_offset = 0;
        int rank = static_cast<int>(batch_shape.size());
        for (int i = rank - 1; i >= 0; --i) {
            int coord = batch % batch_shape[i];
            batch /= batch_shape[i];
            int ai = i - (rank - a_batch_rank), bi = i - (rank - b_batch_rank);
            if (ai >= 0) {
                if (a[ai] != 1) a_offset += coord * a_stride;
                a_stride *= a[ai];
            }
            if (bi >= 0) {
                if (b[bi] != 1) b_offset += coord * b_stride;
                b_stride *= b[bi];
            }
        }
    }
};

bool kernel_matmul_forward(const std::shared_ptr<CatroidTensor>& A, const std::shared_ptr<CatroidTensor>& B, std::shared_ptr<CatroidTensor>& C) {
    MatmulPlan plan;
    if (!A || !B || !C || !plan.initialize(A->shape, B->shape) ||
        C->total_size != plan.batches * plan.m * plan.n) return false;
    int M = plan.m, K = plan.k, N = plan.n;
    std::fill(C->data.begin(), C->data.end(), 0.0f);
    for (int batch = 0; batch < plan.batches; ++batch) {
        int ao, bo;
        plan.offsets(batch, A->shape, B->shape, ao, bo);
        const float* a = A->data.data() + ao;
        const float* b = B->data.data() + bo;
        float* c = C->data.data() + batch * M * N;
        for (int i = 0; i < M; ++i) {
            for (int k = 0; k < K; ++k) {
                float val = a[i * K + k];
                for (int j = 0; j < N; ++j) c[i * N + j] += val * b[k * N + j];
            }
        }
    }
    return true;
}
void kernel_matmul_backward(OpNode& node) {
    auto A = node.input_a; auto B = node.input_b; auto C = node.output;
    MatmulPlan plan;
    if (!A || !B || !C || !plan.initialize(A->shape, B->shape) ||
        C->total_size != plan.batches * plan.m * plan.n ||
        C->grad.size() != static_cast<size_t>(C->total_size)) return;
    int M = plan.m, K = plan.k, N = plan.n;
    for (int batch = 0; batch < plan.batches; ++batch) {
        int ao, bo;
        plan.offsets(batch, A->shape, B->shape, ao, bo);
        const float* a = A->data.data() + ao;
        const float* b = B->data.data() + bo;
        const float* dc = C->grad.data() + batch * M * N;
        if (A->trainable) {
            float* da = A->grad.data() + ao;
            for (int i = 0; i < M; ++i)
                for (int k = 0; k < K; ++k)
                    for (int j = 0; j < N; ++j)
                        da[i * K + k] += dc[i * N + j] * b[k * N + j];
        }
        if (B->trainable) {
            float* db = B->grad.data() + bo;
            for (int k = 0; k < K; ++k)
                for (int i = 0; i < M; ++i)
                    for (int j = 0; j < N; ++j)
                        db[k * N + j] += a[i * K + k] * dc[i * N + j];
        }
    }
}

void kernel_relu_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C) { for (int i = 0; i < A->total_size; ++i) C->data[i] = std::max(0.0f, A->data[i]); }
void kernel_relu_backward(OpNode& node) { if (!node.input_a->trainable) return; for (int i = 0; i < node.output->total_size; ++i) if (node.input_a->data[i] > 0) node.input_a->grad[i] += node.output->grad[i]; }

void kernel_sigmoid_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C) { for (int i = 0; i < A->total_size; ++i) C->data[i] = 1.0f / (1.0f + std::exp(-A->data[i])); }
void kernel_sigmoid_backward(OpNode& node) { if (!node.input_a->trainable) return; for (int i = 0; i < node.output->total_size; ++i) { float val = node.output->data[i]; node.input_a->grad[i] += node.output->grad[i] * val * (1.0f - val); } }

void kernel_tanh_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C) { for (int i = 0; i < A->total_size; ++i) C->data[i] = std::tanh(A->data[i]); }
void kernel_tanh_backward(OpNode& node) { if (!node.input_a->trainable) return; for (int i = 0; i < node.output->total_size; ++i) { float val = node.output->data[i]; node.input_a->grad[i] += node.output->grad[i] * (1.0f - val * val); } }

void kernel_softmax_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C) {
    int cols = A->shape.back();
    int rows = A->total_size / cols;
    for (int i = 0; i < rows; ++i) {
        int offset = i * cols;
        float max_val = A->data[offset];
        for (int j = 0; j < cols; ++j) max_val = std::max(max_val, A->data[offset + j]);
        float sum = 0.0f;
        for (int j = 0; j < cols; ++j) { float val = std::exp(A->data[offset + j] - max_val); C->data[offset + j] = val; sum += val; }
        for (int j = 0; j < cols; ++j) C->data[offset + j] /= sum;
    }
}
void kernel_softmax_backward(OpNode& node) {
    auto S = node.output; auto A = node.input_a; if (!A->trainable) return;
    int cols = S->shape.back();
    for (int offset = 0; offset < S->total_size; offset += cols) {
        float dot = 0.0f;
        for (int j = 0; j < cols; ++j) dot += S->grad[offset + j] * S->data[offset + j];
        for (int j = 0; j < cols; ++j) {
            A->grad[offset + j] += S->data[offset + j] * (S->grad[offset + j] - dot);
        }
    }
}

void kernel_mse_loss_forward(const std::shared_ptr<CatroidTensor>& Pred, const std::shared_ptr<CatroidTensor>& Target, std::shared_ptr<CatroidTensor>& Loss) {
    float total_loss = 0.0f;
    for(int i=0; i<Pred->total_size; i++) { float diff = Pred->data[i] - Target->data[i]; total_loss += diff * diff; }
    Loss->data[0] = total_loss / Pred->total_size;
}
void kernel_mse_loss_backward(OpNode& node) {
    auto Pred = node.input_a; auto Target = node.input_b;
    float scale = 2.0f * node.output->grad[0] / Pred->total_size;
    for (int i = 0; i < Pred->total_size; ++i) {
        float delta = scale * (Pred->data[i] - Target->data[i]);
        if (Pred->trainable) Pred->grad[i] += delta;
        if (Target->trainable) Target->grad[i] -= delta;
    }
}

void kernel_sum_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C) {
    C->data[0] = std::accumulate(A->data.begin(), A->data.end(), 0.0f);
}
void kernel_sum_backward(OpNode& node) {
    if (!node.input_a->trainable) return;
    float grad_val = node.output->grad[0];
    for(int i=0; i < node.input_a->total_size; i++) node.input_a->grad[i] += grad_val;
}

void kernel_layernorm_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C) {
    int cols = A->shape.back();
    int rows = A->total_size / cols;
    const float eps = 1e-5f;
    for (int r = 0; r < rows; ++r) {
        int offset = r * cols;
        float mean = 0.0f;
        for (int c = 0; c < cols; ++c) mean += A->data[offset + c];
        mean /= cols;
        float var = 0.0f;
        for (int c = 0; c < cols; ++c) { float diff = A->data[offset + c] - mean; var += diff * diff; }
        var /= cols;
        float inv_std = 1.0f / std::sqrt(var + eps);
        for (int c = 0; c < cols; ++c) C->data[offset + c] = (A->data[offset + c] - mean) * inv_std;
    }
}
void kernel_layernorm_backward(OpNode& node) {
    auto A = node.input_a; auto C = node.output;
    if (!A->trainable) return;
    int cols = A->shape.back();
    int rows = A->total_size / cols;
    const float eps = 1e-5f;
    for (int r = 0; r < rows; ++r) {
        int offset = r * cols;
        float mean = 0.0f;
        for (int c = 0; c < cols; ++c) mean += A->data[offset + c];
        mean /= cols;
        float var = 0.0f;
        for (int c = 0; c < cols; ++c) { float diff = A->data[offset + c] - mean; var += diff * diff; }
        var /= cols;
        float inv_std = 1.0f / std::sqrt(var + eps);
        float dxhat_sum = 0.0f, dxhat_x_sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float x_hat = (A->data[offset + c] - mean) * inv_std;
            float dy = C->grad[offset + c];
            dxhat_sum += dy; dxhat_x_sum += dy * x_hat;
        }
        for (int c = 0; c < cols; ++c) {
            float x_hat = (A->data[offset + c] - mean) * inv_std;
            float dy = C->grad[offset + c];
            A->grad[offset + c] += (inv_std / cols) * (cols * dy - dxhat_sum - x_hat * dxhat_x_sum);
        }
    }
}

void kernel_gelu_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C) {
    for (int i = 0; i < A->total_size; ++i) {
        float x = A->data[i];
        C->data[i] = 0.5f * x * (1.0f + std::tanh(0.797884f * (x + 0.044715f * x * x * x)));
    }
}
void kernel_gelu_backward(OpNode& node) {
    if (!node.input_a->trainable) return;
    for (int i = 0; i < node.output->total_size; ++i) {
        float x = node.input_a->data[i];
        float cdf = 0.5f * (1.0f + std::tanh(0.797884f * (x + 0.044715f * x * x * x)));
        float pdf = 0.398942f * std::exp(-0.5f * x * x);
        node.input_a->grad[i] += node.output->grad[i] * (cdf + x * pdf);
    }
}

void kernel_leaky_relu_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C) {
    for (int i = 0; i < A->total_size; ++i) C->data[i] = A->data[i] >= 0.0f ? A->data[i] : 0.01f * A->data[i];
}
void kernel_leaky_relu_backward(OpNode& node) {
    if (!node.input_a->trainable) return;
    for (int i = 0; i < node.output->total_size; ++i) node.input_a->grad[i] += node.output->grad[i] * (node.input_a->data[i] >= 0.0f ? 1.0f : 0.01f);
}

void kernel_math_ops_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C, const std::string& op) {
    for (int i = 0; i < A->total_size; ++i) {
        float val = A->data[i];
        if (op == "sqrt") C->data[i] = std::sqrt(std::max(1e-7f, val));
        else if (op == "exp") C->data[i] = std::exp(val);
        else if (op == "log") C->data[i] = std::log(std::max(1e-7f, val));
        else if (op == "clamp") C->data[i] = std::max(-1.0f, std::min(1.0f, val));
    }
}
void kernel_math_ops_backward(OpNode& node) {
    auto A = node.input_a; auto C = node.output;
    if (!A->trainable) return;
    for (int i = 0; i < A->total_size; ++i) {
        float x = A->data[i]; float dy = C->grad[i];
        if (node.op_type == "exp") A->grad[i] += dy * C->data[i];
        else if (node.op_type == "log") A->grad[i] += dy * (1.0f / std::max(1e-7f, x));
        else if (node.op_type == "sqrt") A->grad[i] += dy * (0.5f / std::max(1e-7f, C->data[i]));
        else if (node.op_type == "clamp") A->grad[i] += (x >= -1.0f && x <= 1.0f) ? dy : 0.0f;
    }
}

void kernel_slice_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C, int start_col, int end_col) {
    int in_cols = A->shape.back(), rows = A->total_size / in_cols, out_cols = end_col - start_col;
    for (int r = 0; r < rows; ++r) for (int c = 0; c < out_cols; ++c) C->data[r * out_cols + c] = A->data[r * in_cols + start_col + c];
}
void kernel_slice_backward(OpNode& node, int start_col, int end_col) {
    auto A = node.input_a; auto C = node.output;
    if (!A->trainable) return;
    int in_cols = A->shape.back(), rows = A->total_size / in_cols, out_cols = end_col - start_col;
    for (int r = 0; r < rows; ++r) for (int c = 0; c < out_cols; ++c) A->grad[r * in_cols + start_col + c] += C->grad[r * out_cols + c];
}

void kernel_transpose_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C) {
    int M = A->shape[0], N = A->shape[1];
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) C->data[j * M + i] = A->data[i * N + j];
}
void kernel_transpose_backward(OpNode& node) {
    auto A = node.input_a; auto C = node.output;
    if (!A->trainable) return;
    int M = A->shape[0], N = A->shape[1];
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) A->grad[i * N + j] += C->grad[j * M + i];
}

void kernel_flatten_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C) { C->data = A->data; }
void kernel_flatten_backward(OpNode& node) {
    if (!node.input_a->trainable) return;
    for (int i = 0; i < node.output->total_size; ++i) node.input_a->grad[i] += node.output->grad[i];
}

void exec_layer_attention(const std::string& name, const std::string& input_n, const std::string& output_n, int embed_dim) {
    std::string wq_name = name + "_wq", wk_name = name + "_wk", wv_name = name + "_wv";
    if (g_Tensors.find(wq_name) == g_Tensors.end()) {
        auto wq = std::make_shared<CatroidTensor>(std::vector<int>{embed_dim, embed_dim}, 0.0f, true, wq_name, true);
        auto wk = std::make_shared<CatroidTensor>(std::vector<int>{embed_dim, embed_dim}, 0.0f, true, wk_name, true);
        auto wv = std::make_shared<CatroidTensor>(std::vector<int>{embed_dim, embed_dim}, 0.0f, true, wv_name, true);
        init_xavier(wq->data, embed_dim, embed_dim);
        init_xavier(wk->data, embed_dim, embed_dim);
        init_xavier(wv->data, embed_dim, embed_dim);
        g_Tensors[wq_name] = wq; g_Tensors[wk_name] = wk; g_Tensors[wv_name] = wv;
    }

    auto X = g_Tensors[input_n]; auto WQ = g_Tensors[wq_name]; auto WK = g_Tensors[wk_name]; auto WV = g_Tensors[wv_name];
    if (X->shape.size() != 2 || X->shape[1] != embed_dim ||
        WQ->shape != std::vector<int>{embed_dim, embed_dim} ||
        WK->shape != WQ->shape || WV->shape != WQ->shape) {
        tensor_error("attention", "Invalid input or weight shape"); return;
    }
    int batch_size = X->shape[0];

    auto Q = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, embed_dim}, 0.0f, g_IsTraining, name + "_Q");
    auto K = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, embed_dim}, 0.0f, g_IsTraining, name + "_K");
    auto V = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, embed_dim}, 0.0f, g_IsTraining, name + "_V");

    kernel_matmul_forward(X, WQ, Q); kernel_matmul_forward(X, WK, K); kernel_matmul_forward(X, WV, V);
    if (g_IsTraining) {
        g_Tape.push_back({"matmul", X, WQ, Q});
        g_Tape.push_back({"matmul", X, WK, K});
        g_Tape.push_back({"matmul", X, WV, V});
    }

    auto KT = std::make_shared<CatroidTensor>(std::vector<int>{embed_dim, batch_size}, 0.0f, g_IsTraining, name + "_KT");
    kernel_transpose_forward(K, KT);
    if (g_IsTraining) g_Tape.push_back({"transpose", K, nullptr, KT});

    auto Scores = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, batch_size}, 0.0f, g_IsTraining, name + "_scores");
    kernel_matmul_forward(Q, KT, Scores);
    if (g_IsTraining) g_Tape.push_back({"matmul", Q, KT, Scores});

    float scale = 1.0f / std::sqrt((float)embed_dim);
    auto ScaledScores = std::make_shared<CatroidTensor>(Scores->shape, 0.0f, g_IsTraining, name + "_scaled_scores");
    for (int i = 0; i < Scores->total_size; ++i) ScaledScores->data[i] = Scores->data[i] * scale;
    if (g_IsTraining) g_Tape.push_back({"attention_scale", Scores, nullptr, ScaledScores, {embed_dim}});

    auto AttnWeights = std::make_shared<CatroidTensor>(Scores->shape, 0.0f, g_IsTraining, name + "_attn_weights");
    kernel_softmax_forward(ScaledScores, AttnWeights);
    if (g_IsTraining) g_Tape.push_back({"softmax", ScaledScores, nullptr, AttnWeights});

    auto Out = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, embed_dim}, 0.0f, g_IsTraining, output_n);
    kernel_matmul_forward(AttnWeights, V, Out);
    if (g_IsTraining) g_Tape.push_back({"matmul", AttnWeights, V, Out});

    g_Tensors[output_n] = Out;
}

void kernel_cross_entropy_forward(const std::shared_ptr<CatroidTensor>& Pred, const std::shared_ptr<CatroidTensor>& Target, std::shared_ptr<CatroidTensor>& Loss) {
    float total_loss = 0.0f; const float eps = 1e-7f;
    for (int i = 0; i < Pred->total_size; i++) {
        float p = std::max(eps, std::min(1.0f - eps, Pred->data[i]));
        total_loss -= Target->data[i] * std::log(p);
    }
    Loss->data[0] = total_loss / (Pred->total_size / Pred->shape.back());
}
void kernel_cross_entropy_backward(OpNode& node) {
    auto Pred = node.input_a; auto Target = node.input_b;
    const float eps = 1e-7f;
    float scale = node.output->grad[0] / (Pred->total_size / Pred->shape.back());
    for (int i = 0; i < Pred->total_size; ++i) {
        float p = std::max(eps, std::min(1.0f - eps, Pred->data[i]));
        if (Pred->trainable && Pred->data[i] >= eps && Pred->data[i] <= 1.0f - eps)
            Pred->grad[i] += -Target->data[i] / p * scale;
        if (Target->trainable) Target->grad[i] += -std::log(p) * scale;
    }
}

void kernel_concat_forward(const std::shared_ptr<CatroidTensor>& A, const std::shared_ptr<CatroidTensor>& B, std::shared_ptr<CatroidTensor>& C) {
    int rows = A->shape[0], colsA = A->shape[1], colsB = B->shape[1];
    for (int r = 0; r < rows; ++r) {
        std::copy(A->data.begin() + r * colsA, A->data.begin() + (r + 1) * colsA, C->data.begin() + r * (colsA + colsB));
        std::copy(B->data.begin() + r * colsB, B->data.begin() + (r + 1) * colsB, C->data.begin() + r * (colsA + colsB) + colsA);
    }
}
void kernel_concat_backward(OpNode& node) {
    auto A = node.input_a; auto B = node.input_b; auto C = node.output;
    int rows = A->shape[0], colsA = A->shape[1], colsB = B->shape[1];
    for (int r = 0; r < rows; ++r) {
        if (A->trainable) for (int c = 0; c < colsA; ++c) A->grad[r * colsA + c] += C->grad[r * (colsA + colsB) + c];
        if (B->trainable) for (int c = 0; c < colsB; ++c) B->grad[r * colsB + c] += C->grad[r * (colsA + colsB) + colsA + c];
    }
}

void kernel_dropout_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C, float p, std::vector<float>& mask) {
    mask.resize(A->total_size);
    if (g_IsTraining && p >= 1.0f) {
        std::fill(C->data.begin(), C->data.end(), 0.0f);
        std::fill(mask.begin(), mask.end(), 0.0f);
    } else if (g_IsTraining && p > 0.0f) {
        float scale = 1.0f / (1.0f - p);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        for (int i = 0; i < A->total_size; ++i) {
            if (dist(rng) < p) { C->data[i] = 0.0f; mask[i] = 0.0f; }
            else { C->data[i] = A->data[i] * scale; mask[i] = scale; }
        }
    } else {
        C->data = A->data;
        std::fill(mask.begin(), mask.end(), 1.0f);
    }
}
void kernel_dropout_backward(OpNode& node) {
    if (!node.input_a->trainable) return;
    auto A = node.input_a; auto C = node.output;
    for (size_t i = 0; i < C->total_size; ++i) {
        float m = (i < node.meta_data.size()) ? (float)node.meta_data[i] / 10000.0f : 1.0f;
        A->grad[i] += C->grad[i] * m;
    }
}

void kernel_embedding_forward(const std::shared_ptr<CatroidTensor>& Weight, const std::shared_ptr<CatroidTensor>& InputIDs, std::shared_ptr<CatroidTensor>& Output) {
    int num_indices = InputIDs->total_size, emb_dim = Weight->shape[1], vocab_size = Weight->shape[0];
    for (int i = 0; i < num_indices; ++i) {
        float id = InputIDs->data[i];
        int idx = std::isfinite(id) && id >= 0.0f && static_cast<double>(id) < vocab_size ? static_cast<int>(id) : -1;
        if (idx >= 0 && idx < vocab_size) std::copy(Weight->data.begin() + idx * emb_dim, Weight->data.begin() + (idx + 1) * emb_dim, Output->data.begin() + i * emb_dim);
        else std::fill(Output->data.begin() + i * emb_dim, Output->data.begin() + (i + 1) * emb_dim, 0.0f);
    }
}
void kernel_embedding_backward(OpNode& node) {
    auto Weight = node.input_a; auto InputIDs = node.input_b; auto Output = node.output;
    if (!Weight->trainable) return;
    int num_indices = InputIDs->total_size, emb_dim = Weight->shape[1], vocab_size = Weight->shape[0];
    for (int i = 0; i < num_indices; ++i) {
        float id = InputIDs->data[i];
        int idx = std::isfinite(id) && id >= 0.0f && static_cast<double>(id) < vocab_size ? static_cast<int>(id) : -1;
        if (idx >= 0 && idx < vocab_size) for (int d = 0; d < emb_dim; ++d) Weight->grad[idx * emb_dim + d] += Output->grad[i * emb_dim + d];
    }
}

void kernel_maxpool2d_forward(const std::shared_ptr<CatroidTensor>& A, std::shared_ptr<CatroidTensor>& C, int pool_size, int stride, std::vector<int>& max_indices) {
    int in_h = A->shape.size() >= 2 ? A->shape[A->shape.size() - 2] : 1;
    int in_w = A->shape.back();
    int channels = std::max(1, A->total_size / (in_h * in_w));
    int out_h = (in_h - pool_size) / stride + 1, out_w = (in_w - pool_size) / stride + 1;
    max_indices.resize(C->total_size);
    for (int c = 0; c < channels; ++c) {
        for (int oh = 0; oh < out_h; ++oh) {
            for (int ow = 0; ow < out_w; ++ow) {
                float max_val = -std::numeric_limits<float>::infinity(); int max_idx = -1;
                int ih_base = oh * stride, iw_base = ow * stride;
                for (int kh = 0; kh < pool_size; ++kh) {
                    for (int kw = 0; kw < pool_size; ++kw) {
                        int ih = ih_base + kh, iw = iw_base + kw;
                        if (ih < in_h && iw < in_w) {
                            int idx = (c * in_h + ih) * in_w + iw;
                            if (max_idx < 0 || A->data[idx] > max_val) { max_val = A->data[idx]; max_idx = idx; }
                        }
                    }
                }
                int out_idx = (c * out_h + oh) * out_w + ow;
                C->data[out_idx] = max_val; max_indices[out_idx] = max_idx;
            }
        }
    }
}
void kernel_maxpool2d_backward(OpNode& node) {
    auto A = node.input_a; auto C = node.output;
    if (!A->trainable) return;
    for (size_t out_idx = 0; out_idx < C->total_size; ++out_idx) {
        int in_max_idx = node.meta_data[out_idx];
        if (in_max_idx >= 0 && in_max_idx < A->total_size) A->grad[in_max_idx] += C->grad[out_idx];
    }
}

void exec_layer_lstm_cell(const std::string& name, const std::string& input_n, const std::string& h_in_n, const std::string& c_in_n,
                          const std::string& h_out_n, const std::string& c_out_n, int in_dim, int hidden_dim) {
    std::string w_name = name + "_w", b_name = name + "_b";
    int concat_dim = in_dim + hidden_dim;
    if (g_Tensors.find(w_name) == g_Tensors.end()) {
        auto w = std::make_shared<CatroidTensor>(std::vector<int>{concat_dim, 4 * hidden_dim}, 0.0f, true, w_name, true);
        init_xavier(w->data, concat_dim, 4 * hidden_dim);
        g_Tensors[w_name] = w;
        g_Tensors[b_name] = std::make_shared<CatroidTensor>(std::vector<int>{1, 4 * hidden_dim}, 0.0f, true, b_name, true);
    }

    auto X = g_Tensors[input_n]; auto Hin = g_Tensors[h_in_n]; auto Cin = g_Tensors[c_in_n];
    auto W = g_Tensors[w_name]; auto B = g_Tensors[b_name];
    if (X->shape.size() != 2 || X->shape[1] != in_dim || Hin->shape != std::vector<int>{X->shape[0], hidden_dim} ||
        Cin->shape != Hin->shape || W->shape != std::vector<int>{concat_dim, 4 * hidden_dim} || B->total_size != 4 * hidden_dim) {
        tensor_error("lstm", "Invalid input or weight shape"); return;
    }
    int batch_size = X->shape[0];

    auto XH = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, concat_dim}, 0.0f, g_IsTraining, name + "_xh");
    kernel_concat_forward(X, Hin, XH);
    if (g_IsTraining) g_Tape.push_back({"concat", X, Hin, XH});

    auto Gates_tmp = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, 4 * hidden_dim}, 0.0f, g_IsTraining, name + "_gtmp");
    kernel_matmul_forward(XH, W, Gates_tmp);
    if (g_IsTraining) g_Tape.push_back({"matmul", XH, W, Gates_tmp});

    auto Gates = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, 4 * hidden_dim}, 0.0f, g_IsTraining, name + "_gates");
    kernel_add_forward(Gates_tmp, B, Gates);
    if (g_IsTraining) g_Tape.push_back({"add", Gates_tmp, B, Gates});

    auto f_raw = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, hidden_dim}, 0.0f, g_IsTraining, name + "_fraw");
    auto i_raw = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, hidden_dim}, 0.0f, g_IsTraining, name + "_iraw");
    auto c_raw = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, hidden_dim}, 0.0f, g_IsTraining, name + "_craw");
    auto o_raw = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, hidden_dim}, 0.0f, g_IsTraining, name + "_oraw");

    kernel_slice_forward(Gates, f_raw, 0, hidden_dim);
    kernel_slice_forward(Gates, i_raw, hidden_dim, 2 * hidden_dim);
    kernel_slice_forward(Gates, c_raw, 2 * hidden_dim, 3 * hidden_dim);
    kernel_slice_forward(Gates, o_raw, 3 * hidden_dim, 4 * hidden_dim);

    if (g_IsTraining) {
        g_Tape.push_back({"slice", Gates, nullptr, f_raw, {0, hidden_dim}});
        g_Tape.push_back({"slice", Gates, nullptr, i_raw, {hidden_dim, 2 * hidden_dim}});
        g_Tape.push_back({"slice", Gates, nullptr, c_raw, {2 * hidden_dim, 3 * hidden_dim}});
        g_Tape.push_back({"slice", Gates, nullptr, o_raw, {3 * hidden_dim, 4 * hidden_dim}});
    }

    auto f = std::make_shared<CatroidTensor>(f_raw->shape, 0.0f, g_IsTraining, name + "_f");
    auto i = std::make_shared<CatroidTensor>(i_raw->shape, 0.0f, g_IsTraining, name + "_i");
    auto c_tilde = std::make_shared<CatroidTensor>(c_raw->shape, 0.0f, g_IsTraining, name + "_ctilde");
    auto o = std::make_shared<CatroidTensor>(o_raw->shape, 0.0f, g_IsTraining, name + "_o");

    kernel_sigmoid_forward(f_raw, f); kernel_sigmoid_forward(i_raw, i);
    kernel_tanh_forward(c_raw, c_tilde); kernel_sigmoid_forward(o_raw, o);

    if (g_IsTraining) {
        g_Tape.push_back({"sigmoid", f_raw, nullptr, f});
        g_Tape.push_back({"sigmoid", i_raw, nullptr, i});
        g_Tape.push_back({"tanh", c_raw, nullptr, c_tilde});
        g_Tape.push_back({"sigmoid", o_raw, nullptr, o});
    }

    auto f_cin = std::make_shared<CatroidTensor>(f->shape, 0.0f, g_IsTraining, name + "_fcin");
    auto i_ctilde = std::make_shared<CatroidTensor>(i->shape, 0.0f, g_IsTraining, name + "_ictilde");
    kernel_mul_forward(f, Cin, f_cin); kernel_mul_forward(i, c_tilde, i_ctilde);

    auto Cout = std::make_shared<CatroidTensor>(f->shape, 0.0f, g_IsTraining, c_out_n);
    kernel_add_forward(f_cin, i_ctilde, Cout);

    if (g_IsTraining) {
        g_Tape.push_back({"mul", f, Cin, f_cin});
        g_Tape.push_back({"mul", i, c_tilde, i_ctilde});
        g_Tape.push_back({"add", f_cin, i_ctilde, Cout});
    }

    auto tanh_cout = std::make_shared<CatroidTensor>(Cout->shape, 0.0f, g_IsTraining, name + "_tanhcout");
    kernel_tanh_forward(Cout, tanh_cout);

    auto Hout = std::make_shared<CatroidTensor>(Cout->shape, 0.0f, g_IsTraining, h_out_n);
    kernel_mul_forward(o, tanh_cout, Hout);

    if (g_IsTraining) {
        g_Tape.push_back({"tanh", Cout, nullptr, tanh_cout});
        g_Tape.push_back({"mul", o, tanh_cout, Hout});
    }

    g_Tensors[c_out_n] = Cout; g_Tensors[h_out_n] = Hout;
}

void exec_layer_gru_cell(const std::string& name, const std::string& input_n, const std::string& h_in_n,
                         const std::string& h_out_n, int in_dim, int hidden_dim) {
    std::string w_name = name + "_w", b_name = name + "_b";
    int concat_dim = in_dim + hidden_dim;
    if (g_Tensors.find(w_name) == g_Tensors.end()) {
        auto w = std::make_shared<CatroidTensor>(std::vector<int>{concat_dim, 3 * hidden_dim}, 0.0f, true, w_name, true);
        init_xavier(w->data, concat_dim, 3 * hidden_dim);
        g_Tensors[w_name] = w;
        g_Tensors[b_name] = std::make_shared<CatroidTensor>(std::vector<int>{1, 3 * hidden_dim}, 0.0f, true, b_name, true);
    }

    auto X = g_Tensors[input_n]; auto Hin = g_Tensors[h_in_n];
    auto W = g_Tensors[w_name]; auto B = g_Tensors[b_name];
    if (X->shape.size() != 2 || X->shape[1] != in_dim || Hin->shape != std::vector<int>{X->shape[0], hidden_dim} ||
        W->shape != std::vector<int>{concat_dim, 3 * hidden_dim} || B->total_size != 3 * hidden_dim) {
        tensor_error("gru", "Invalid input or weight shape"); return;
    }
    int batch_size = X->shape[0];

    auto XH = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, concat_dim}, 0.0f, g_IsTraining, name + "_xh");
    kernel_concat_forward(X, Hin, XH);
    if (g_IsTraining) g_Tape.push_back({"concat", X, Hin, XH});

    auto Gates_tmp = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, 3 * hidden_dim}, 0.0f, g_IsTraining, name + "_gtmp");
    kernel_matmul_forward(XH, W, Gates_tmp);
    if (g_IsTraining) g_Tape.push_back({"matmul", XH, W, Gates_tmp});

    auto Gates = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, 3 * hidden_dim}, 0.0f, g_IsTraining, name + "_gates");
    kernel_add_forward(Gates_tmp, B, Gates);
    if (g_IsTraining) g_Tape.push_back({"add", Gates_tmp, B, Gates});

    auto r_raw = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, hidden_dim}, 0.0f, g_IsTraining, name + "_rraw");
    auto z_raw = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, hidden_dim}, 0.0f, g_IsTraining, name + "_zraw");
    auto n_raw = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, hidden_dim}, 0.0f, g_IsTraining, name + "_nraw");

    kernel_slice_forward(Gates, r_raw, 0, hidden_dim);
    kernel_slice_forward(Gates, z_raw, hidden_dim, 2 * hidden_dim);
    kernel_slice_forward(Gates, n_raw, 2 * hidden_dim, 3 * hidden_dim);

    auto r = std::make_shared<CatroidTensor>(r_raw->shape, 0.0f, g_IsTraining, name + "_r");
    auto z = std::make_shared<CatroidTensor>(z_raw->shape, 0.0f, g_IsTraining, name + "_z");
    auto n = std::make_shared<CatroidTensor>(n_raw->shape, 0.0f, g_IsTraining, name + "_n");

    kernel_sigmoid_forward(r_raw, r); kernel_sigmoid_forward(z_raw, z); kernel_tanh_forward(n_raw, n);

    auto Hout = std::make_shared<CatroidTensor>(r->shape, 0.0f, g_IsTraining, h_out_n);
    for (int i = 0; i < Hout->total_size; ++i) {
        float zv = z->data[i];
        Hout->data[i] = (1.0f - zv) * n->data[i] + zv * Hin->data[i];
    }
    g_Tensors[h_out_n] = Hout;
}

void exec_layer_linear(const std::string& name, const std::string& input_n, const std::string& output_n, int in_f, int out_f) {
    std::string w_name = name + "_w", b_name = name + "_b";
    if (g_Tensors.find(w_name) == g_Tensors.end()) {
        auto w = std::make_shared<CatroidTensor>(std::vector<int>{in_f, out_f}, 0.0f, true, w_name, true);
        init_xavier(w->data, in_f, out_f);
        g_Tensors[w_name] = w;
        g_Tensors[b_name] = std::make_shared<CatroidTensor>(std::vector<int>{1, out_f}, 0.0f, true, b_name, true);
    }

    auto X = g_Tensors[input_n]; auto W = g_Tensors[w_name]; auto B = g_Tensors[b_name];
    if (X->shape.size() > 2 || X->shape.back() != in_f ||
        W->shape != std::vector<int>{in_f, out_f} || B->total_size != out_f) {
        tensor_error("linear", "Invalid input or weight shape"); return;
    }
    int batch_size = X->shape.size() == 1 ? 1 : X->shape[0];
    auto Temp = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, out_f}, 0.0f, g_IsTraining, name + "_tmp_matmul");

    if (!kernel_matmul_forward(X, W, Temp)) { tensor_error("linear", "Incompatible shapes"); return; }
    if (g_IsTraining) g_Tape.push_back({"matmul", X, W, Temp});

    auto Res = std::make_shared<CatroidTensor>(std::vector<int>{batch_size, out_f}, 0.0f, g_IsTraining, output_n);
    kernel_add_forward(Temp, B, Res);
    if (g_IsTraining) g_Tape.push_back({"add", Temp, B, Res});

    g_Tensors[output_n] = Res;
}

void exec_layer_conv2d(const std::string& name, const std::string& input_n, const std::string& output_n, int in_c, int out_c, int k_size, int stride) {
    std::string w_name = name + "_w", b_name = name + "_b";
    if (g_Tensors.find(w_name) == g_Tensors.end()) {
        auto w = std::make_shared<CatroidTensor>(std::vector<int>{out_c, in_c, k_size, k_size}, 0.0f, true, w_name, true);
        init_xavier(w->data, in_c * k_size * k_size, out_c);
        g_Tensors[w_name] = w;
        g_Tensors[b_name] = std::make_shared<CatroidTensor>(std::vector<int>{out_c}, 0.0f, true, b_name, true);
    }

    auto X = g_Tensors[input_n]; auto W = g_Tensors[w_name]; auto B = g_Tensors[b_name];
    int in_h = X->shape.size() >= 2 ? X->shape[X->shape.size() - 2] : X->shape[0];
    int in_w = X->shape.back();
    if (X->shape.size() < 2 || X->total_size / in_h / in_w != in_c ||
        k_size > in_h || k_size > in_w || W->shape != std::vector<int>{out_c, in_c, k_size, k_size} ||
        B->total_size != out_c) {
        tensor_error("conv2d", "Invalid input, kernel or weight shape"); return;
    }
    int out_h = (in_h - k_size) / stride + 1, out_w = (in_w - k_size) / stride + 1;

    auto Res = std::make_shared<CatroidTensor>(std::vector<int>{out_c, out_h, out_w}, 0.0f, g_IsTraining, output_n);
    for (int oc = 0; oc < out_c; ++oc) {
        for (int oh = 0; oh < out_h; ++oh) {
            for (int ow = 0; ow < out_w; ++ow) {
                float sum = B->data[oc];
                int ih_base = oh * stride, iw_base = ow * stride;
                for (int ic = 0; ic < in_c; ++ic) {
                    for (int kh = 0; kh < k_size; ++kh) {
                        for (int kw = 0; kw < k_size; ++kw) {
                            int x_idx = (ic * in_h + (ih_base + kh)) * in_w + (iw_base + kw);
                            int w_idx = ((oc * in_c + ic) * k_size + kh) * k_size + kw;
                            sum += X->data[x_idx] * W->data[w_idx];
                        }
                    }
                }
                Res->data[(oc * out_h + oh) * out_w + ow] = sum;
            }
        }
    }
    g_Tensors[output_n] = Res;
}

static bool execute_tensor_op(const std::string& res_n, const std::string& a_n, const std::string& b_n, const std::string& op_type) {
    auto a = g_Tensors.find(a_n);
    if (a == g_Tensors.end()) return false;
    auto A = a->second;
    bool binary = op_type == "add" || op_type == "sub" || op_type == "mul" || op_type == "matmul" ||
                  op_type == "mse_loss" || op_type == "cross_entropy" || op_type == "concat";
    auto b = g_Tensors.find(b_n);
    auto B = binary && b != g_Tensors.end() ? b->second : nullptr;
    if (binary && !B) return false;
    if ((op_type == "mse_loss" || op_type == "cross_entropy") && A->total_size != B->total_size) return false;
    // Keep PocketTensor's existing repeated-right-hand-side arithmetic, but reject partial repeats.
    if ((op_type == "add" || op_type == "sub" || op_type == "mul") &&
        (B->total_size <= 0 || A->total_size % B->total_size != 0)) return false;
    std::shared_ptr<CatroidTensor> R;
    bool is_trainable = g_IsTraining && (A->trainable || (B && B->trainable));

    if (op_type == "add") { R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n); kernel_add_forward(A, B, R); }
    else if (op_type == "sub") { R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n); kernel_sub_forward(A, B, R); }
    else if (op_type == "mul") { R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n); kernel_mul_forward(A, B, R); }
    else if (op_type == "matmul") {
        MatmulPlan plan;
        if (!plan.initialize(A->shape, B->shape)) return false;
        R = std::make_shared<CatroidTensor>(plan.output_shape, 0.0f, is_trainable, res_n);
        if (!kernel_matmul_forward(A, B, R)) return false;
    }
    else if (op_type == "relu") { R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n); kernel_relu_forward(A, R); }
    else if (op_type == "sigmoid") { R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n); kernel_sigmoid_forward(A, R); }
    else if (op_type == "tanh") { R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n); kernel_tanh_forward(A, R); }
    else if (op_type == "softmax") { R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n); kernel_softmax_forward(A, R); }
    else if (op_type == "mse_loss") { R = std::make_shared<CatroidTensor>(std::vector<int>{1}, 0.0f, is_trainable, res_n); kernel_mse_loss_forward(A, B, R); }
    else if (op_type == "sum") { R = std::make_shared<CatroidTensor>(std::vector<int>{1}, 0.0f, is_trainable, res_n); kernel_sum_forward(A, R); }
    else if (op_type == "concat") {
        if (A->shape.size() == 2 && B->shape.size() == 2 && A->shape[0] == B->shape[0] && A->shape[1] <= std::numeric_limits<int>::max() - B->shape[1]) {
            std::vector<int> res_shape = {A->shape[0], A->shape[1] + B->shape[1]};
            R = std::make_shared<CatroidTensor>(res_shape, 0.0f, is_trainable, res_n);
            kernel_concat_forward(A, B, R);
        }
    }
    else if (op_type == "cross_entropy") { R = std::make_shared<CatroidTensor>(std::vector<int>{1}, 0.0f, is_trainable, res_n); kernel_cross_entropy_forward(A, B, R); }
    else if (op_type == "transpose") {
        if (A->shape.size() == 2) {
            std::vector<int> res_shape = {A->shape[1], A->shape[0]};
            R = std::make_shared<CatroidTensor>(res_shape, 0.0f, is_trainable, res_n);
            kernel_transpose_forward(A, R);
        }
    }
    else if (op_type == "layernorm") { R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n); kernel_layernorm_forward(A, R); }
    else if (op_type == "gelu") { R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n); kernel_gelu_forward(A, R); }
    else if (op_type == "leaky_relu") { R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n); kernel_leaky_relu_forward(A, R); }
    else if (op_type == "sqrt" || op_type == "exp" || op_type == "log" || op_type == "clamp") { R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n); kernel_math_ops_forward(A, R, op_type); }
    else if (op_type == "flatten") { R = std::make_shared<CatroidTensor>(std::vector<int>{1, A->total_size}, 0.0f, is_trainable, res_n); kernel_flatten_forward(A, R); }

    if (!R) return false;
    g_Tensors[res_n] = R;
    if (is_trainable) g_Tape.push_back({op_type, A, B, R});
    return true;

}

static void zero_all_gradients() {
    std::unordered_set<CatroidTensor*> seen;
    auto zero = [&seen](const std::shared_ptr<CatroidTensor>& t) {
        if (t && seen.insert(t.get()).second) t->zero_grad();
    };
    for (const auto& entry : g_Tensors) zero(entry.second);
    for (const auto& node : g_Tape) {
        zero(node.input_a);
        zero(node.input_b);
        zero(node.output);
    }
}

static bool backward_from(const std::string& loss_n) {
    auto loss = g_Tensors.find(loss_n);
    if (loss == g_Tensors.end()) return false;
    zero_all_gradients();
    auto L = loss->second;
    L->grad.assign(L->total_size, 1.0f);
    std::unordered_set<CatroidTensor*> reachable{L.get()};
    for (int i = (int)g_Tape.size() - 1; i >= 0; i--) {
        auto& node = g_Tape[i];
        if (!reachable.count(node.output.get()) || node.output->grad.size() != static_cast<size_t>(node.output->total_size)) continue;
        if (node.input_a && node.input_a->trainable) reachable.insert(node.input_a.get());
        if (node.input_b && node.input_b->trainable) reachable.insert(node.input_b.get());
        if (node.op_type == "add") kernel_add_backward(node);
        else if (node.op_type == "sub") kernel_sub_backward(node);
        else if (node.op_type == "mul") kernel_mul_backward(node);
        else if (node.op_type == "matmul") kernel_matmul_backward(node);
        else if (node.op_type == "relu") kernel_relu_backward(node);
        else if (node.op_type == "sigmoid") kernel_sigmoid_backward(node);
        else if (node.op_type == "tanh") kernel_tanh_backward(node);
        else if (node.op_type == "softmax") kernel_softmax_backward(node);
        else if (node.op_type == "attention_scale" && node.input_a->trainable) {
            float scale = 1.0f / std::sqrt(static_cast<float>(node.meta_data[0]));
            for (int j = 0; j < node.output->total_size; ++j) node.input_a->grad[j] += scale * node.output->grad[j];
        }
        else if (node.op_type == "mse_loss") kernel_mse_loss_backward(node);
        else if (node.op_type == "sum") kernel_sum_backward(node);
        else if (node.op_type == "reshape") {
            if (node.input_a->trainable) for(int j=0; j<node.output->total_size; j++) node.input_a->grad[j] += node.output->grad[j];
        }
        else if (node.op_type == "concat") kernel_concat_backward(node);
        else if (node.op_type == "cross_entropy") kernel_cross_entropy_backward(node);
        else if (node.op_type == "transpose") kernel_transpose_backward(node);
        else if (node.op_type == "layernorm") kernel_layernorm_backward(node);
        else if (node.op_type == "slice") kernel_slice_backward(node, node.meta_data[0], node.meta_data[1]);
        else if (node.op_type == "embedding") kernel_embedding_backward(node);
        else if (node.op_type == "gelu") kernel_gelu_backward(node);
        else if (node.op_type == "leaky_relu") kernel_leaky_relu_backward(node);
        else if (node.op_type == "sqrt" || node.op_type == "exp" || node.op_type == "log" || node.op_type == "clamp") kernel_math_ops_backward(node);
        else if (node.op_type == "flatten") kernel_flatten_backward(node);
        else if (node.op_type == "maxpool2d") kernel_maxpool2d_backward(node);
        else if (node.op_type == "dropout") kernel_dropout_backward(node);
    }
    return true;
}

static void step_sgd(float lr) {
    for (auto const& [name, t] : g_Tensors) {
        if (t->parameter) for (int i = 0; i < t->total_size; ++i) t->data[i] -= lr * t->grad[i];
    }
    g_Tape.clear();
}

static bool resolve_reshape(std::vector<int>& shape, int expected) {
    if (shape.empty()) return false;
    int inferred = -1, product = 1;
    for (int i = 0; i < static_cast<int>(shape.size()); ++i) {
        int dim = shape[i];
        if (dim == -1 && inferred < 0) inferred = i;
        else {
            if (dim <= 0 || product > std::numeric_limits<int>::max() / dim) return false;
            product *= dim;
        }
    }
    if (inferred >= 0) {
        if (expected % product != 0) return false;
        shape[inferred] = expected / product;
        product = expected;
    }
    return product == expected;
}

static bool flat_index(const std::vector<int>& shape, const std::string& indices, int& result) {
    std::stringstream ss(indices);
    std::string item;
    std::vector<int> coords;
    if (indices.empty() || indices.back() == ',') return false;
    while (std::getline(ss, item, ',')) {
        try {
            size_t parsed = 0;
            int coord = std::stoi(item, &parsed);
            if (item.find_first_not_of(" \t\r\n", parsed) != std::string::npos) return false;
            coords.push_back(coord);
        } catch (const std::exception&) { return false; }
    }
    if (coords.size() != shape.size()) return false;
    result = 0;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (coords[i] < 0 || coords[i] >= shape[i]) return false;
        result = result * shape[i] + coords[i];
    }
    return true;
}

#ifndef POCKETENSOR_HOST_TEST
extern "C" {
#define JNI_ML(name) Java_org_catrobat_catroid_ml_MLBridge_##name

static bool read_shape(JNIEnv* env, jintArray input, std::vector<int>& shape) {
    if (!input) return false;
    jsize dim = env->GetArrayLength(input);
    if (dim <= 0) return false;
    jint* data = env->GetIntArrayElements(input, nullptr);
    if (!data) return false;
    try {
        shape.assign(data, data + dim);
    } catch (...) {
        env->ReleaseIntArrayElements(input, data, JNI_ABORT);
        throw;
    }
    env->ReleaseIntArrayElements(input, data, JNI_ABORT);
    return true;
}

static void create_tensor(JNIEnv* env, jstring name_j, jintArray shape_j, jfloat value,
                          jboolean trainable, int mode, jfloat stddev = 1.0f) {
    if (!name_j) return;
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    if (!name) return;
    try {
        std::vector<int> shape;
        int size = 0;
        if (!read_shape(env, shape_j, shape) || !checked_shape_size(shape, size) ||
            (mode == 2 && (!std::isfinite(stddev) || stddev < 0.0f))) {
            tensor_error("create", "Invalid tensor shape or standard deviation");
        } else {
            std::lock_guard<std::mutex> lock(g_MnnMutex);
            auto t = std::make_shared<CatroidTensor>(shape, value, trainable, name, trainable);
            if (mode == 1) {
                float limit = std::sqrt(6.0f / size);
                std::uniform_real_distribution<float> distribution(-limit, limit);
                for (float& v : t->data) v = distribution(rng);
            } else if (mode == 2 && stddev > 0.0f) {
                std::normal_distribution<float> distribution(value, stddev);
                for (float& v : t->data) v = distribution(rng);
            }
            g_Tensors[name] = t;
            g_AdamStates.erase(name);
        }
    } catch (const std::exception& e) { tensor_error("create", e.what()); }
    env->ReleaseStringUTFChars(name_j, name);
}

JNIEXPORT void JNICALL
JNI_ML(nativeCreateRandomTensor)(JNIEnv *env, jclass, jstring name_j, jintArray shape_j, jboolean trainable) {
    create_tensor(env, name_j, shape_j, 0.0f, trainable, 1);
}

JNIEXPORT void JNICALL
JNI_ML(nativeCreateTensor)(JNIEnv *env, jclass, jstring name_j, jintArray shape_j, jfloat val, jboolean trainable) {
    create_tensor(env, name_j, shape_j, val, trainable, 0);
}

JNIEXPORT jfloat JNICALL
JNI_ML(nativeGetTensorValueByIndex)(JNIEnv *env, jclass, jstring name_j, jint index) {
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    float res = 0.0f;
    if (g_Tensors.count(name)) {
        auto t = g_Tensors[name];
        if (index >= 0 && index < t->total_size) res = t->data[index];
    }
    env->ReleaseStringUTFChars(name_j, name);
    return res;
}

JNIEXPORT jint JNICALL
JNI_ML(nativeArgMax)(JNIEnv *env, jclass, jstring name_j) {
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    int res = -1;
    if (g_Tensors.count(name)) {
        auto t = g_Tensors[name];
        auto it = std::max_element(t->data.begin(), t->data.end());
        res = std::distance(t->data.begin(), it);
    }
    env->ReleaseStringUTFChars(name_j, name);
    return res;
}

JNIEXPORT void JNICALL
JNI_ML(nativeReshape)(JNIEnv* env, jclass, jstring name_j, jintArray new_shape_j) {
    if (!name_j) return;
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    if (!name) return;
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    try {
        auto it = g_Tensors.find(name);
        std::vector<int> shape;
        if (it != g_Tensors.end() && read_shape(env, new_shape_j, shape) &&
            resolve_reshape(shape, it->second->total_size)) {
            auto t = it->second;
            auto R = std::make_shared<CatroidTensor>(shape, 0.0f, t->trainable, name, t->parameter);
            R->data = t->data;
            g_Tensors[name] = R;
            if (g_IsTraining && t->trainable) g_Tape.push_back({"reshape", t, nullptr, R});
        } else {
            tensor_error("reshape", "Invalid shape or different element count");
        }
    } catch (const std::exception& e) { tensor_error("reshape", e.what()); }
    env->ReleaseStringUTFChars(name_j, name);
}

JNIEXPORT void JNICALL
JNI_ML(nativeLayerLinear)(JNIEnv *env, jclass, jstring name_j, jstring in_j, jstring out_j, jint in_f, jint out_f) {
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    const char* in_n = env->GetStringUTFChars(in_j, nullptr);
    const char* out_n = env->GetStringUTFChars(out_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    try {
        if (!(in_f > 0 && out_f > 0)) tensor_error("linear", "Invalid layer dimensions");
        else if (g_Tensors.count(in_n)) exec_layer_linear(name, in_n, out_n, in_f, out_f);
    } catch (const std::exception& e) { tensor_error("linear", e.what()); }
    env->ReleaseStringUTFChars(name_j, name);
    env->ReleaseStringUTFChars(in_j, in_n);
    env->ReleaseStringUTFChars(out_j, out_n);
}

JNIEXPORT void JNICALL
JNI_ML(nativeResetEngine)(JNIEnv *, jclass) {
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    g_Tensors.clear(); g_Tape.clear(); g_AdamStates.clear(); g_IsTraining = false;
}

JNIEXPORT void JNICALL
JNI_ML(nativeOp)(JNIEnv *env, jclass, jstring res_j, jstring a_j, jstring b_j, jstring op_j) {
    if (!res_j || !a_j || !op_j) return;
    const char* res = env->GetStringUTFChars(res_j, nullptr);
    const char* a = env->GetStringUTFChars(a_j, nullptr);
    const char* b = b_j ? env->GetStringUTFChars(b_j, nullptr) : nullptr;
    const char* op = env->GetStringUTFChars(op_j, nullptr);
    if (res && a && op && (!b_j || b)) {
        std::lock_guard<std::mutex> lock(g_MnnMutex);
        try {
            if (!execute_tensor_op(res, a, b ? b : "", op))
                tensor_error(op, "Invalid operation, missing tensor, or incompatible shapes");
        } catch (const std::exception& e) { tensor_error(op, e.what()); }
    }
    if (res) env->ReleaseStringUTFChars(res_j, res);
    if (a) env->ReleaseStringUTFChars(a_j, a);
    if (b) env->ReleaseStringUTFChars(b_j, b);
    if (op) env->ReleaseStringUTFChars(op_j, op);
}

JNIEXPORT void JNICALL
JNI_ML(nativeBackward)(JNIEnv *env, jclass, jstring loss_j) {
    if (!loss_j) return;
    const char* loss = env->GetStringUTFChars(loss_j, nullptr);
    if (!loss) return;
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    try {
        if (!backward_from(loss)) tensor_error("backward", "Loss tensor not found");
    } catch (const std::exception& e) { tensor_error("backward", e.what()); }
    env->ReleaseStringUTFChars(loss_j, loss);
}

JNIEXPORT void JNICALL
JNI_ML(nativeSetTensorArray)(JNIEnv *env, jclass, jstring name_j, jfloatArray data_j) {
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    jfloat* data_ptr = env->GetFloatArrayElements(data_j, nullptr);
    int len = env->GetArrayLength(data_j);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (g_Tensors.count(name)) {
        auto t = g_Tensors[name];
        int count = std::min(len, t->total_size);
        for (int i = 0; i < count; i++) t->data[i] = data_ptr[i];
    }
    env->ReleaseFloatArrayElements(data_j, data_ptr, JNI_ABORT);
    env->ReleaseStringUTFChars(name_j, name);
}

JNIEXPORT void JNICALL
JNI_ML(nativeSetOneHot)(JNIEnv *env, jclass, jstring name_j, jint active_index) {
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (g_Tensors.count(name)) {
        auto t = g_Tensors[name];
        std::fill(t->data.begin(), t->data.end(), 0.0f);
        if (active_index >= 0 && active_index < t->total_size) t->data[active_index] = 1.0f;
    }
    env->ReleaseStringUTFChars(name_j, name);
}

JNIEXPORT jint JNICALL
JNI_ML(nativeSampleCategorical)(JNIEnv *env, jclass, jstring name_j) {
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    int chosen_index = 0;
    if (g_Tensors.count(name)) {
        auto t = g_Tensors[name];
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float r = dist(rng), cumulative = 0.0f;
        for (int i = 0; i < t->total_size; i++) {
            cumulative += t->data[i];
            if (r <= cumulative) { chosen_index = i; break; }
        }
    }
    env->ReleaseStringUTFChars(name_j, name);
    return chosen_index;
}

JNIEXPORT void JNICALL
JNI_ML(nativeSetTensor)(JNIEnv *env, jclass, jstring name_j, jstring data_j) {
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    const char* data_raw = env->GetStringUTFChars(data_j, nullptr);
    std::string s = data_raw;
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (g_Tensors.count(name)) {
        auto t = g_Tensors[name];
        std::replace(s.begin(), s.end(), '\n', ',');
        std::replace(s.begin(), s.end(), ';', ',');
        std::stringstream ss(s); std::string item; int i = 0;
        while (std::getline(ss, item, ',') && i < t->total_size) {
            try { if (!item.empty()) t->data[i++] = std::stof(item); } catch (...) {}
        }
    }
    env->ReleaseStringUTFChars(name_j, name);
    env->ReleaseStringUTFChars(data_j, data_raw);
}

JNIEXPORT void JNICALL
JNI_ML(nativeSetTensorByIndex)(JNIEnv *env, jclass, jstring name_j, jint index, jfloat value) {
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (g_Tensors.count(name)) {
        auto t = g_Tensors[name];
        if (index >= 0 && index < t->total_size) t->data[index] = value;
    }
    env->ReleaseStringUTFChars(name_j, name);
}

JNIEXPORT void JNICALL
JNI_ML(nativeStep)(JNIEnv*, jclass, jfloat lr) {
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    step_sgd(lr);
}

JNIEXPORT jfloatArray JNICALL
JNI_ML(nativeGetTensor)(JNIEnv *env, jclass, jstring name_j) {
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (!g_Tensors.count(name)) { env->ReleaseStringUTFChars(name_j, name); return nullptr; }
    auto t = g_Tensors[name];
    jfloatArray result = env->NewFloatArray(t->total_size);
    if (result) env->SetFloatArrayRegion(result, 0, t->total_size, t->data.data());
    env->ReleaseStringUTFChars(name_j, name);
    return result;
}

JNIEXPORT jstring JNICALL
JNI_ML(nativeGetTensorAsString)(JNIEnv *env, jclass, jstring name_j) {
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (!g_Tensors.count(name)) { env->ReleaseStringUTFChars(name_j, name); return env->NewStringUTF(""); }
    auto t = g_Tensors[name];
    std::stringstream ss; int last_dim = t->shape.back();
    for (int i = 0; i < t->total_size; i++) {
        ss << t->data[i];
        if ((i + 1) % last_dim == 0) { if (i != t->total_size - 1) ss << "\n"; }
        else ss << ",";
    }
    env->ReleaseStringUTFChars(name_j, name);
    return env->NewStringUTF(ss.str().c_str());
}

JNIEXPORT jstring JNICALL
JNI_ML(nativeGetTensorFormatted)(JNIEnv *env, jobject, jstring name_j) {
    return JNI_ML(nativeGetTensorAsString)(env, nullptr, name_j);
}

JNIEXPORT jstring JNICALL
JNI_ML(nativeGetShape)(JNIEnv *env, jclass, jstring name_j) {
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (!g_Tensors.count(name)) { env->ReleaseStringUTFChars(name_j, name); return env->NewStringUTF("none"); }
    auto t = g_Tensors[name];
    std::string res = "";
    for(size_t i=0; i < t->shape.size(); i++) res += std::to_string(t->shape[i]) + (i == t->shape.size()-1 ? "" : ",");
    env->ReleaseStringUTFChars(name_j, name);
    return env->NewStringUTF(res.c_str());
}

JNIEXPORT jfloat JNICALL
JNI_ML(nativeGetValueND)(JNIEnv *env, jclass, jstring name_j, jstring indices_j) {
    if (!name_j || !indices_j) return 0.0f;
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    const char* indices = env->GetStringUTFChars(indices_j, nullptr);
    float result = 0.0f;
    if (name && indices) {
        std::lock_guard<std::mutex> lock(g_MnnMutex);
        try {
            auto it = g_Tensors.find(name);
            int index;
            if (it != g_Tensors.end() && flat_index(it->second->shape, indices, index))
                result = it->second->data[index];
            else tensor_error("getValueND", "Invalid index or tensor");
        } catch (const std::exception& e) { tensor_error("getValueND", e.what()); }
    }
    if (name) env->ReleaseStringUTFChars(name_j, name);
    if (indices) env->ReleaseStringUTFChars(indices_j, indices);
    return result;
}

JNIEXPORT jint JNICALL
JNI_ML(nativeGetTotalSize)(JNIEnv *env, jclass, jstring name_j) {
    if (name_j == nullptr) return -1;
    const char* name = env->GetStringUTFChars(name_j, nullptr);
    if (name == nullptr) return -1;
    jint result = -1;
    {
        std::lock_guard<std::mutex> lock(g_MnnMutex);
        if (g_Tensors.count(name)) result = g_Tensors[name]->total_size;
    }
    env->ReleaseStringUTFChars(name_j, name);
    return result;
}

JNIEXPORT void JNICALL
JNI_ML(nativeSetTrainingMode)(JNIEnv *, jclass, jboolean mode) {
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    g_IsTraining = mode;
    if (!mode) { g_Tape.clear(); g_Tape.shrink_to_fit(); }
}

#define PT_MAGIC "PT01"

JNIEXPORT void JNICALL
JNI_ML(nativeSaveModel)(JNIEnv *env, jclass, jstring path_j) {
    const char* path = env->GetStringUTFChars(path_j, nullptr);
    std::ofstream fs(path, std::ios::binary);
    if (!fs.is_open()) { env->ReleaseStringUTFChars(path_j, path); return; }
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    fs.write(PT_MAGIC, 4);
    int count = 0;
    for (auto const& [name, t] : g_Tensors) if (t->parameter) count++;
    fs.write((char*)&count, sizeof(int));
    for (auto const& [name, t] : g_Tensors) {
        if (!t->parameter) continue;
        int name_len = name.size();
        fs.write((char*)&name_len, sizeof(int));
        fs.write(name.c_str(), name_len);
        int dims = t->shape.size();
        fs.write((char*)&dims, sizeof(int));
        fs.write((char*)t->shape.data(), sizeof(int) * dims);
        fs.write((char*)t->data.data(), sizeof(float) * t->total_size);
    }
    fs.close();
    env->ReleaseStringUTFChars(path_j, path);
}

JNIEXPORT jboolean JNICALL
JNI_ML(nativeLoadModel)(JNIEnv *env, jclass, jstring path_j) {
    if (!path_j) return JNI_FALSE;
    const char* path = env->GetStringUTFChars(path_j, nullptr);
    if (!path) return JNI_FALSE;
    bool success = false;
    try {
        std::ifstream fs(path, std::ios::binary | std::ios::ate);
        if (fs) {
            auto end = fs.tellg();
            fs.seekg(0);
            char magic[4]{};
            int count = 0;
            auto remaining = [&]() -> std::streamoff {
                auto at = fs.tellg();
                return at < 0 ? 0 : end - at;
            };
            std::map<std::string, std::shared_ptr<CatroidTensor>> loaded;
            if (fs.read(magic, 4) && std::strncmp(magic, PT_MAGIC, 4) == 0 &&
                fs.read(reinterpret_cast<char*>(&count), sizeof(count)) && count >= 0 &&
                count <= remaining() / (3 * sizeof(int) + sizeof(float))) {
                success = true;
                for (int i = 0; i < count; ++i) {
                    int name_len = 0, dims = 0, size = 0;
                    if (!fs.read(reinterpret_cast<char*>(&name_len), sizeof(name_len)) ||
                        name_len <= 0 || name_len > remaining()) { success = false; break; }
                    std::string name(name_len, '\0');
                    if (!fs.read(name.data(), name_len) || !fs.read(reinterpret_cast<char*>(&dims), sizeof(dims)) ||
                        dims <= 0 || dims > remaining() / static_cast<std::streamoff>(sizeof(int))) {
                        success = false; break;
                    }
                    std::vector<int> shape(dims);
                    if (!fs.read(reinterpret_cast<char*>(shape.data()), sizeof(int) * shape.size()) ||
                        !checked_shape_size(shape, size) ||
                        size > remaining() / static_cast<std::streamoff>(sizeof(float))) { success = false; break; }
                    auto t = std::make_shared<CatroidTensor>(shape, 0.0f, true, name, true);
                    if (!fs.read(reinterpret_cast<char*>(t->data.data()), sizeof(float) * t->data.size())) {
                        success = false; break;
                    }
                    loaded[name] = std::move(t);
                }
                if (success) {
                    std::lock_guard<std::mutex> lock(g_MnnMutex);
                    for (auto& entry : loaded) {
                        g_AdamStates.erase(entry.first);
                        g_Tensors[entry.first] = std::move(entry.second);
                    }
                    g_Tape.clear();
                }
            }
        }
    } catch (const std::exception& e) { tensor_error("load", e.what()); success = false; }
    env->ReleaseStringUTFChars(path_j, path);
    return success ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
JNI_ML(nativeDropout)(JNIEnv *env, jclass, jstring res_j, jstring input_j, jfloat p) {
    const char* res_n = env->GetStringUTFChars(res_j, nullptr);
    const char* in_n = env->GetStringUTFChars(input_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (g_Tensors.count(in_n)) {
        auto A = g_Tensors[in_n];
        bool is_trainable = g_IsTraining && A->trainable;
        auto R = std::make_shared<CatroidTensor>(A->shape, 0.0f, is_trainable, res_n);
        std::vector<float> mask;
        kernel_dropout_forward(A, R, p, mask);
        g_Tensors[res_n] = R;
        if (is_trainable) {
            OpNode node; node.op_type = "dropout"; node.input_a = A; node.output = R;
            node.meta_data.resize(mask.size());
            for (size_t i = 0; i < mask.size(); ++i) node.meta_data[i] = (int)(mask[i] * 10000.0f);
            g_Tape.push_back(node);
        }
    }
    env->ReleaseStringUTFChars(res_j, res_n);
    env->ReleaseStringUTFChars(input_j, in_n);
}

JNIEXPORT void JNICALL
JNI_ML(nativeLayerConv2D)(JNIEnv *env, jclass, jstring layerName_j, jstring input_j, jstring output_j, jint inC, jint outC, jint kSize, jint stride) {
    const char* layer_n = env->GetStringUTFChars(layerName_j, nullptr);
    const char* in_n = env->GetStringUTFChars(input_j, nullptr);
    const char* out_n = env->GetStringUTFChars(output_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    try {
        if (!(inC > 0 && outC > 0 && kSize > 0 && stride > 0)) tensor_error("conv2d", "Invalid layer dimensions");
        else if (g_Tensors.count(in_n)) exec_layer_conv2d(layer_n, in_n, out_n, inC, outC, kSize, stride);
    } catch (const std::exception& e) { tensor_error("conv2d", e.what()); }
    env->ReleaseStringUTFChars(layerName_j, layer_n);
    env->ReleaseStringUTFChars(input_j, in_n);
    env->ReleaseStringUTFChars(output_j, out_n);
}

JNIEXPORT void JNICALL
JNI_ML(nativeLayerEmbedding)(JNIEnv *env, jclass, jstring layerName_j, jstring input_j, jstring output_j, jint vocabSize, jint embDim) {
    const char* layer_n = env->GetStringUTFChars(layerName_j, nullptr);
    const char* in_n = env->GetStringUTFChars(input_j, nullptr);
    const char* out_n = env->GetStringUTFChars(output_j, nullptr);
    std::string w_name = std::string(layer_n) + "_weight";
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    try {
        if (vocabSize <= 0 || embDim <= 0) {
            tensor_error("embedding", "Invalid vocabulary or embedding dimensions");
        } else {
            if (g_Tensors.find(w_name) == g_Tensors.end()) {
                auto w = std::make_shared<CatroidTensor>(std::vector<int>{vocabSize, embDim}, 0.0f, true, w_name, true);
                init_xavier(w->data, vocabSize, embDim);
                g_Tensors[w_name] = w;
            }
            if (g_Tensors.count(in_n) && g_Tensors[w_name]->shape == std::vector<int>{vocabSize, embDim}) {
                auto X = g_Tensors[in_n]; auto W = g_Tensors[w_name];
                int num_tokens = X->total_size;
                auto Res = std::make_shared<CatroidTensor>(std::vector<int>{num_tokens, embDim}, 0.0f, g_IsTraining, out_n);
                kernel_embedding_forward(W, X, Res);
                g_Tensors[out_n] = Res;
                if (g_IsTraining) g_Tape.push_back({"embedding", W, X, Res});
            }
        }
    } catch (const std::exception& e) { tensor_error("embedding", e.what()); }
    env->ReleaseStringUTFChars(layerName_j, layer_n);
    env->ReleaseStringUTFChars(input_j, in_n);
    env->ReleaseStringUTFChars(output_j, out_n);
}

JNIEXPORT void JNICALL
JNI_ML(nativeSlice)(JNIEnv *env, jclass, jstring res_j, jstring input_j, jint start_col, jint end_col) {
    const char* res_n = env->GetStringUTFChars(res_j, nullptr);
    const char* in_n = env->GetStringUTFChars(input_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (g_Tensors.count(in_n)) {
        auto A = g_Tensors[in_n];
        if (start_col >= 0 && end_col > start_col && end_col <= A->shape.back()) {
            int out_cols = end_col - start_col;
            auto shape = A->shape;
            if (shape.size() == 1) shape.insert(shape.begin(), 1);
            shape.back() = out_cols;
            bool is_trainable = g_IsTraining && A->trainable;
            auto R = std::make_shared<CatroidTensor>(shape, 0.0f, is_trainable, res_n);
            kernel_slice_forward(A, R, start_col, end_col);
            g_Tensors[res_n] = R;
            if (is_trainable) g_Tape.push_back({"slice", A, nullptr, R, {start_col, end_col}});
        }
    }
    env->ReleaseStringUTFChars(res_j, res_n);
    env->ReleaseStringUTFChars(input_j, in_n);
}

JNIEXPORT void JNICALL
JNI_ML(nativeCreateNormalTensor)(JNIEnv *env, jclass, jstring name_j, jintArray shape_j, jfloat mean, jfloat stddev, jboolean trainable) {
    create_tensor(env, name_j, shape_j, mean, trainable, 2, stddev);
}

JNIEXPORT void JNICALL
JNI_ML(nativeZeroGrad)(JNIEnv *, jclass) {
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    zero_all_gradients();
}

JNIEXPORT void JNICALL
JNI_ML(nativeLayerAttention)(JNIEnv *env, jclass, jstring layerName_j, jstring input_j, jstring output_j, jint embedDim) {
    const char* layer_n = env->GetStringUTFChars(layerName_j, nullptr);
    const char* in_n = env->GetStringUTFChars(input_j, nullptr);
    const char* out_n = env->GetStringUTFChars(output_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    try {
        if (!(embedDim > 0)) tensor_error("attention", "Invalid layer dimensions");
        else if (g_Tensors.count(in_n)) exec_layer_attention(layer_n, in_n, out_n, embedDim);
    } catch (const std::exception& e) { tensor_error("attention", e.what()); }
    env->ReleaseStringUTFChars(layerName_j, layer_n);
    env->ReleaseStringUTFChars(input_j, in_n);
    env->ReleaseStringUTFChars(output_j, out_n);
}

JNIEXPORT void JNICALL
JNI_ML(nativeClipGrad)(JNIEnv *, jclass, jfloat max_norm) {
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    float total_sum = 0.0f;
    for (auto const& [name, t] : g_Tensors) {
        if (!t->parameter) continue;
        for (float g : t->grad) total_sum += g * g;
    }
    float norm = std::sqrt(total_sum);
    if (norm > max_norm && norm > 1e-6f) {
        float scale = max_norm / norm;
        for (auto const& [name, t] : g_Tensors) {
            if (!t->parameter) continue;
            for (float &g : t->grad) g *= scale;
        }
    }
}

JNIEXPORT void JNICALL
JNI_ML(nativeStepAdam)(JNIEnv *, jclass, jfloat lr) {
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    for (auto const& [name, t] : g_Tensors) {
        if (!t->parameter) continue;
        if (g_AdamStates.find(name) == g_AdamStates.end() ||
            g_AdamStates[name].m.size() != t->data.size()) {
            g_AdamStates[name].m.assign(t->total_size, 0.0f);
            g_AdamStates[name].v.assign(t->total_size, 0.0f);
            g_AdamStates[name].t = 0;
        }
        AdamState& st = g_AdamStates[name]; st.t++;
        float bias_correction1 = 1.0f - std::pow(beta1, st.t);
        float bias_correction2 = 1.0f - std::pow(beta2, st.t);
        for (int i = 0; i < t->total_size; i++) {
            float grad = std::max(-5.0f, std::min(5.0f, t->grad[i]));
            st.m[i] = beta1 * st.m[i] + (1.0f - beta1) * grad;
            st.v[i] = beta2 * st.v[i] + (1.0f - beta2) * grad * grad;
            float m_hat = st.m[i] / bias_correction1;
            float v_hat = st.v[i] / bias_correction2;
            t->data[i] -= lr * m_hat / (std::sqrt(v_hat) + eps);
            t->grad[i] = 0.0f;
        }
    }
    g_Tape.clear();
}

JNIEXPORT void JNICALL
JNI_ML(nativeMaxPool2D)(JNIEnv *env, jclass, jstring res_j, jstring input_j, jint poolSize, jint stride) {
    const char* res_n = env->GetStringUTFChars(res_j, nullptr);
    const char* in_n = env->GetStringUTFChars(input_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (g_Tensors.count(in_n)) {
        auto A = g_Tensors[in_n];
        int in_h = A->shape.size() >= 2 ? A->shape[A->shape.size() - 2] : 1;
        int in_w = A->shape.back();
        int channels = std::max(1, A->total_size / (in_h * in_w));
        if (poolSize > 0 && stride > 0 && poolSize <= in_h && poolSize <= in_w) {
            int out_h = (in_h - poolSize) / stride + 1, out_w = (in_w - poolSize) / stride + 1;
            bool is_trainable = g_IsTraining && A->trainable;
            auto R = std::make_shared<CatroidTensor>(std::vector<int>{channels, out_h, out_w}, 0.0f, is_trainable, res_n);
            std::vector<int> max_indices;
            kernel_maxpool2d_forward(A, R, poolSize, stride, max_indices);
            g_Tensors[res_n] = R;
            if (is_trainable) g_Tape.push_back({"maxpool2d", A, nullptr, R, max_indices});
        }
    }
    env->ReleaseStringUTFChars(res_j, res_n);
    env->ReleaseStringUTFChars(input_j, in_n);
}

JNIEXPORT void JNICALL
JNI_ML(nativeStepAdamW)(JNIEnv *, jclass, jfloat lr, jfloat weightDecay) {
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    for (auto const& [name, t] : g_Tensors) {
        if (!t->parameter) continue;
        if (g_AdamStates.find(name) == g_AdamStates.end() ||
            g_AdamStates[name].m.size() != t->data.size()) {
            g_AdamStates[name].m.assign(t->total_size, 0.0f);
            g_AdamStates[name].v.assign(t->total_size, 0.0f);
            g_AdamStates[name].t = 0;
        }
        AdamState& st = g_AdamStates[name]; st.t++;
        float bias_correction1 = 1.0f - std::pow(beta1, st.t);
        float bias_correction2 = 1.0f - std::pow(beta2, st.t);
        for (int i = 0; i < t->total_size; i++) {
            t->data[i] -= lr * weightDecay * t->data[i];
            float grad = std::max(-5.0f, std::min(5.0f, t->grad[i]));
            st.m[i] = beta1 * st.m[i] + (1.0f - beta1) * grad;
            st.v[i] = beta2 * st.v[i] + (1.0f - beta2) * grad * grad;
            float m_hat = st.m[i] / bias_correction1;
            float v_hat = st.v[i] / bias_correction2;
            t->data[i] -= lr * m_hat / (std::sqrt(v_hat) + eps);
            t->grad[i] = 0.0f;
        }
    }
    g_Tape.clear();
}

JNIEXPORT void JNICALL
JNI_ML(nativeLayerLstmCell)(JNIEnv *env, jclass, jstring layerName_j, jstring input_j, jstring hIn_j, jstring cIn_j, jstring hOut_j, jstring cOut_j, jint inDim, jint hiddenDim) {
    const char* layer_n = env->GetStringUTFChars(layerName_j, nullptr);
    const char* in_n = env->GetStringUTFChars(input_j, nullptr);
    const char* hin_n = env->GetStringUTFChars(hIn_j, nullptr);
    const char* cin_n = env->GetStringUTFChars(cIn_j, nullptr);
    const char* hout_n = env->GetStringUTFChars(hOut_j, nullptr);
    const char* cout_n = env->GetStringUTFChars(cOut_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (g_Tensors.count(in_n) && g_Tensors.count(hin_n) && g_Tensors.count(cin_n)) {
        try {
            if (inDim <= 0 || hiddenDim <= 0 || hiddenDim > std::numeric_limits<int>::max() / 4 ||
                inDim > std::numeric_limits<int>::max() - hiddenDim)
                tensor_error("lstm", "Invalid layer dimensions");
            else exec_layer_lstm_cell(layer_n, in_n, hin_n, cin_n, hout_n, cout_n, inDim, hiddenDim);
        } catch (const std::exception& e) { tensor_error("lstm", e.what()); }
    }
    env->ReleaseStringUTFChars(layerName_j, layer_n); env->ReleaseStringUTFChars(input_j, in_n);
    env->ReleaseStringUTFChars(hIn_j, hin_n); env->ReleaseStringUTFChars(cIn_j, cin_n);
    env->ReleaseStringUTFChars(hOut_j, hout_n); env->ReleaseStringUTFChars(cOut_j, cout_n);
}

JNIEXPORT void JNICALL
JNI_ML(nativeLayerGruCell)(JNIEnv *env, jclass, jstring layerName_j, jstring input_j, jstring hIn_j, jstring hOut_j, jint inDim, jint hiddenDim) {
    const char* layer_n = env->GetStringUTFChars(layerName_j, nullptr);
    const char* in_n = env->GetStringUTFChars(input_j, nullptr);
    const char* hin_n = env->GetStringUTFChars(hIn_j, nullptr);
    const char* hout_n = env->GetStringUTFChars(hOut_j, nullptr);
    std::lock_guard<std::mutex> lock(g_MnnMutex);
    if (g_Tensors.count(in_n) && g_Tensors.count(hin_n)) {
        try {
            if (inDim <= 0 || hiddenDim <= 0 || hiddenDim > std::numeric_limits<int>::max() / 3 ||
                inDim > std::numeric_limits<int>::max() - hiddenDim)
                tensor_error("gru", "Invalid layer dimensions");
            else exec_layer_gru_cell(layer_n, in_n, hin_n, hout_n, inDim, hiddenDim);
        } catch (const std::exception& e) { tensor_error("gru", e.what()); }
    }
    env->ReleaseStringUTFChars(layerName_j, layer_n); env->ReleaseStringUTFChars(input_j, in_n);
    env->ReleaseStringUTFChars(hIn_j, hin_n); env->ReleaseStringUTFChars(hOut_j, hout_n);
}

} // extern "C"
#endif // POCKETENSOR_HOST_TEST
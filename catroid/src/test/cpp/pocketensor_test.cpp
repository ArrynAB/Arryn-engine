// Host regression tests for the actual PocketTensor engine.
// From this directory: g++ -std=c++17 -O2 -Wall pocketensor_test.cpp -o /tmp/pocketensor-test && /tmp/pocketensor-test
#define POCKETENSOR_HOST_TEST
#include "../../main/cpp/pocketensor.cpp"
#include <cassert>
#include <iostream>

static void reset() {
    g_Tensors.clear();
    g_Tape.clear();
    g_AdamStates.clear();
    g_IsTraining = true;
}

static std::shared_ptr<CatroidTensor> tensor(const std::string& name, std::vector<int> shape,
                                             std::vector<float> values, bool train = true) {
    auto t = std::make_shared<CatroidTensor>(shape, 0.0f, train, name, train);
    assert(t->data.size() == values.size());
    t->data = values;
    g_Tensors[name] = t;
    return t;
}

static void near(float actual, float expected, float tolerance = 1e-4f) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << "Expected " << expected << ", got " << actual << "\n";
        std::abort();
    }
}

static void equal(const std::vector<float>& actual, const std::vector<float>& expected) {
    assert(actual.size() == expected.size());
    for (size_t i = 0; i < actual.size(); ++i) near(actual[i], expected[i]);
}

static void op(const char* out, const char* a, const char* b, const char* kind) {
    assert(execute_tensor_op(out, a, b, kind));
}

static void matrix_product() {
    reset();
    auto a = tensor("a", {2,3}, {1,2,3,4,5,6});
    auto b = tensor("b", {3,2}, {7,8,9,10,11,12});
    op("c", "a", "b", "matmul");
    assert((g_Tensors["c"]->shape == std::vector<int>{2,2}));
    equal(g_Tensors["c"]->data, {58,64,139,154});
    assert(backward_from("c"));
    equal(a->grad, {15,19,23,15,19,23});
    equal(b->grad, {5,5,7,7,9,9});
}

static void vector_products() {
    reset();
    auto a = tensor("a", {3}, {1,2,3});
    auto b = tensor("b", {3}, {4,5,6});
    op("dot", "a", "b", "matmul");
    assert((g_Tensors["dot"]->shape == std::vector<int>{1}));
    equal(g_Tensors["dot"]->data, {32});
    assert(backward_from("dot"));
    equal(a->grad, {4,5,6});
    equal(b->grad, {1,2,3});
    tensor("m", {3,2}, {1,2,3,4,5,6});
    op("vm", "a", "m", "matmul");
    assert((g_Tensors["vm"]->shape == std::vector<int>{2}));
    equal(g_Tensors["vm"]->data, {22,28});
    tensor("n", {2,3}, {1,2,3,4,5,6});
    op("mv", "n", "a", "matmul");
    assert((g_Tensors["mv"]->shape == std::vector<int>{2}));
    equal(g_Tensors["mv"]->data, {14,32});
}

static void batch_broadcast() {
    reset();
    auto a = tensor("a", {2,1,1,2}, {1,2,3,4});
    auto b = tensor("b", {1,3,2,1}, {1,10,2,20,3,30});
    op("out", "a", "b", "matmul");
    assert((g_Tensors["out"]->shape == std::vector<int>{2,3,1,1}));
    equal(g_Tensors["out"]->data, {21,42,63,43,86,129});
    assert(backward_from("out"));
    equal(a->grad, {6,60,6,60});
    equal(b->grad, {4,6,4,6,4,6});
}

static void invalid_shapes_and_missing_operands() {
    reset();
    tensor("a", {2,3}, {1,2,3,4,5,6});
    tensor("b", {2,2}, {1,2,3,4});
    tensor("out", {1}, {42}, false);
    assert(!execute_tensor_op("out", "a", "b", "matmul"));
    assert(!execute_tensor_op("out", "a", "missing", "matmul"));
    assert(!execute_tensor_op("out", "a", "b", "mse_loss"));
    assert(!execute_tensor_op("out", "a", "b", "add"));
    equal(g_Tensors["out"]->data, {42});
    assert(g_Tape.empty());
    int size;
    assert(!checked_shape_size({0,3}, size));
    assert(!checked_shape_size({-1,3}, size));
    assert(!checked_shape_size({50000,50000}, size));
    assert(!checked_shape_size({}, size));
    MatmulPlan plan;
    assert(!plan.initialize({2,2,3}, {3,3,1}));
    assert(!plan.initialize({50000,1}, {1,50000}));
}

static void reshape_and_index() {
    std::vector<int> shape{2,-1,3};
    assert(resolve_reshape(shape, 24));
    assert((shape == std::vector<int>{2,4,3}));
    std::vector<int> bad{-1,-1};
    assert(!resolve_reshape(bad, 24));
    std::vector<int> bad2{7,-1};
    assert(!resolve_reshape(bad2, 24));
    int index;
    assert(flat_index({2,3}, "1, 2", index) && index == 5);
    assert(!flat_index({2,3}, "0,3", index));
    assert(!flat_index({2,3}, "1,-1", index));
    assert(!flat_index({2,3}, "1,2x", index));
    assert(!flat_index({2,3}, "1", index));
}

static void chained_loss_and_trainable_weights() {
    reset();
    auto x = tensor("x", {1,2}, {2,3}, false);
    auto w = tensor("w", {2,1}, {1,1});
    tensor("target", {1}, {1}, false);
    tensor("scale", {1}, {0.5f}, false);
    op("pred", "x", "w", "matmul");
    op("mse", "pred", "target", "mse_loss");
    op("loss", "mse", "scale", "mul");
    // Unrelated, untrained branch must not cause a backward crash.
    op("junk", "target", "scale", "mse_loss");
    assert(backward_from("loss"));
    near(g_Tensors["loss"]->data[0], 8.0f);
    equal(w->grad, {8,12});
    assert(backward_from("loss"));
    equal(w->grad, {8,12});
    step_sgd(0.01f);
    equal(w->data, {0.92f,0.88f});
    equal(x->data, {2,3});
    equal(g_Tensors["pred"]->data, {5});
    equal(g_Tensors["loss"]->data, {8});
}

static void softmax_and_cross_entropy() {
    reset();
    auto logits = tensor("logits", {2,2,2}, {0,0,1,2,-2,-2,3,4});
    tensor("targets", {2,2,2}, {1,0,0,1,1,0,0,1}, false);
    op("p", "logits", "", "softmax");
    for (int i = 0; i < 8; i += 2) near(g_Tensors["p"]->data[i] + g_Tensors["p"]->data[i+1], 1.0f);
    op("loss", "p", "targets", "cross_entropy");
    assert(backward_from("loss"));
    auto probs = g_Tensors["p"]->data;
    auto target = g_Tensors["targets"]->data;
    for (int i = 0; i < 8; ++i) near(logits->grad[i], (probs[i] - target[i]) / 4);
}

static void rank_three_layernorm_and_vector_slice() {
    reset();
    tensor("a", {2,2,2}, {1,3,2,4,3,5,4,6});
    op("norm", "a", "", "layernorm");
    for (int i = 0; i < 8; i += 2) {
        near(g_Tensors["norm"]->data[i], -0.999995f);
        near(g_Tensors["norm"]->data[i+1], 0.999995f);
    }
    auto a = tensor("vector", {4}, {1,2,3,4});
    auto b = std::make_shared<CatroidTensor>(std::vector<int>{1,2}, 0.0f, true);
    kernel_slice_forward(a, b, 1, 3);
    equal(b->data, {2,3});
    b->grad = {7,8};
    OpNode node{"slice", a, nullptr, b};
    kernel_slice_backward(node, 1, 3);
    equal(a->grad, {0,7,8,0});
}

static void linear_training() {
    reset();
    tensor("x", {2}, {2,3}, false);
    auto w = tensor("layer_w", {2,1}, {1,1});
    auto b = tensor("layer_b", {1,1}, {0});
    tensor("target", {1,1}, {1}, false);
    float first = 0, last = 0;
    for (int i = 0; i < 30; ++i) {
        exec_layer_linear("layer", "x", "y", 2, 1);
        op("loss", "y", "target", "mse_loss");
        last = g_Tensors["loss"]->data[0];
        if (i == 0) first = last;
        assert(backward_from("loss"));
        step_sgd(0.01f);
    }
    assert(last < first * 0.001f);
}

int main() {
    matrix_product(); vector_products(); batch_broadcast(); invalid_shapes_and_missing_operands();
    reshape_and_index(); chained_loss_and_trainable_weights(); softmax_and_cross_entropy();
    rank_three_layernorm_and_vector_slice(); linear_training();
    std::cout << "9 PocketTensor regression groups passed\n";
}

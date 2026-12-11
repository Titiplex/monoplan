#include "neural_network.h"
#include "perceptron.h"
#include "dataset.h"
#include <map>
#include <vector>

#define LEARN Perceptron::ONLINE

using namespace std;

struct Next
{
    bool next;
    Dataset dataset;
};

Next return_next(const Perceptron& p)
{
    Dataset new_dataset;
    bool next = false;

    for (const auto& [vec, out] : p.get_learn_data())
    {
        // we don't want to iterate over already correct data
        auto tau = out >= 0 ? 1 : p.output(vec) * out;
        if (tau < 0) next = true;
        new_dataset.emplace(vec, tau);
    }
    return {next, new_dataset};
}

size_t NN::learn(const size_t max_singular_epochs)
{
    int i = 0;
    while (true)
    {
        auto p = this->layer[i];
        p.learn(LEARN, 1, 1, max_singular_epochs);

        // get if adding perceptron is needed and if so the adequate dataset
        auto [next, dataset] = return_next(p);
        if (!next) break;

        auto next_perceptron = Perceptron(n, p.get_eta(), p.get_bias(), dataset);
        layer.push_back(next_perceptron);
        i++;
    }

    return i + 1;
}

#include <stdexcept>
#include <cmath>

#include "perceptron.h"

using namespace std;

double score(const vector<double>& weights, const vector<double>& x, const double biais)
{
    if (x.size() != weights.size())
        throw invalid_argument("incorrect dimension");

    double score = 0;

    for (int i = 0; i < weights.size(); i++)
    {
        score += weights[i] * x[i];
    }

    return score + biais;
}

double norm(const vector<double>& x)
{
    double norm = 0;

    for (const double i : x) norm += pow(i, 2);

    return sqrt(norm);
}

vector<double> add(const vector<double>& a, const double c)
{
    vector<double> x;

    for (const auto i : a) x.push_back(i + c);

    return x;
}

vector<double> div(const vector<double>& a, const double c)
{
    vector<double> x;

    for (const auto i : a) x.push_back(i / c);

    return x;
}

size_t Perceptron::learn_minimerror(
    const size_t max_epochs, double beta, const double deltabeta)
{
    for (size_t epoch = 0; epoch < max_epochs; ++epoch)
    {
        if (this->verify()) return epoch;

        double biais_correction = 0;
        vector weights_correction(this->weights.size(), 0.0);

        const double norme_actuelle = hypot(norm(this->weights), this->biais);

        for (const auto& [x, y] : this->learn_data)
        {
            const double scored = score(this->weights, x, this->biais);
            const double gamma = norme_actuelle > 0.0
                                     ? y * scored / norme_actuelle
                                     : 0.0;
            const double a = 1.0 / pow(cosh(beta * gamma / 2.0), 2);

            biais_correction += a * y;

            for (size_t j = 0; j < x.size(); ++j)
                weights_correction[j] += a * y * x[j];
        }

        this->biais += this->eta * biais_correction;

        for (size_t j = 0; j < this->weights.size(); ++j)
            this->weights[j] += this->eta * weights_correction[j];

        if (
            const double n = hypot(norm(this->weights), this->biais);
            n > 0.0
        )
        {
            this->weights = div(this->weights, n);
            this->biais /= n;
        }

        beta += deltabeta;
    }

    return this->verify() ? max_epochs : static_cast<size_t>(-1);
}

size_t Perceptron::learn_minimerror_double(const size_t max_epochs, double beta, const double deltabeta,
                                           const double rapport)
{
    if (!isfinite(rapport) || rapport <= 0.0) throw invalid_argument(
        "Le rapport beta_plus / beta_moins doit etre positif");

    for (size_t epoch = 0; epoch < max_epochs; ++epoch)
    {
        if (this->verify()) return epoch;

        const double beta_plus = beta;
        const double beta_moins = beta / rapport;

        double biais_correction = 0;
        vector weights_correction(this->weights.size(), 0.0);

        const double norme_actuelle = hypot(norm(this->weights), this->biais);

        for (const auto& [x, y] : this->learn_data)
        {
            const double scored = score(this->weights, x, this->biais);
            const double gamma = norme_actuelle > 0.0
                                     ? y * scored / norme_actuelle
                                     : 0.0;
            const double beta_exemple = gamma > 0.0 ? beta_plus : beta_moins;
            const double a = 1.0 / pow(cosh(beta_exemple * gamma / 2.0), 2);
            biais_correction += a * y;

            for (size_t j = 0; j < x.size(); ++j)
                weights_correction[j] += a * y * x[j];
        }

        this->biais += this->eta * biais_correction;

        for (size_t j = 0; j < this->weights.size(); ++j)
            this->weights[j] += this->eta * weights_correction[j];

        if (
            const double n = hypot(norm(this->weights), this->biais);
            n > 0.0
        )
        {
            this->weights = div(this->weights, n);
            this->biais /= n;
        }

        beta += deltabeta;
    }

    return this->verify() ? max_epochs : static_cast<size_t>(-1);
}

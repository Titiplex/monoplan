#include <iostream>
#include <matplot/matplot.h>
#include <vector>
#include <random>
#include <utility>

#include "dataset.h"
#include "perceptron.h"

using namespace std;

double error_rate(const Perceptron& model, const Dataset& data)
{
    if (data.empty()) throw invalid_argument("Dataset vide");

    size_t errors = 0;

    for (const auto& [x, target] : data)
        if (model.output(x) != target)
            ++errors;

    return static_cast<double>(errors) / static_cast<double>(data.size());
}

void print_weights(ostream& out, const vector<double>& weights, const double bias)
{
    out << "b = " << bias << endl;
    for (size_t j = 0; j < weights.size(); ++j)
        out << "w" << j + 1 << " = " << weights[j] << endl;
}

template <class Model>
void print_stabilities(ostream& out, const Model& model, const Dataset& data)
{
    out << "Exemple\tClasse\tPrediction\tStabilite" << endl;
    size_t index = 0;
    for (const auto& [x, target] : data)
        out << ++index << '\t' << target << '\t' << model.output(x)
            << '\t' << model.stability(x, target) << endl;
}

void draw_stability(
    const Dataset& test_data,
    const Dataset& learn_data,
    const Perceptron& perceptron,
    const string& filename
)
{
    vector<double> indices;
    vector<double> gammas;

    indices.reserve(test_data.size());
    gammas.reserve(test_data.size());

    size_t index = 0;
    size_t errors = 0;

    cout << endl << "Exemple\tClasse\tPrediction\tStabilite" << endl;

    for (const auto& [x, target] : test_data)
    {
        ++index;

        const int prediction = perceptron.output(x);
        const double gamma = perceptron.stability(x, target);

        indices.push_back(static_cast<double>(index));
        gammas.push_back(gamma);

        if (prediction != target)
            ++errors;

        cout << index << '\t'
            << target << '\t'
            << prediction << '\t'
            << gamma << endl;
    }

    cout << "Erreurs sur test : " << errors << '/' << test_data.size() << endl;

    if (!learn_data.empty() && !test_data.empty())
    {
        struct PlotGroup
        {
            vector<double> indices;
            vector<double> distances;
        };

        PlotGroup train_mines;
        PlotGroup train_rocks;
        PlotGroup test_mines;
        PlotGroup test_rocks;

        size_t position = 0;

        const auto collect = [&](
            const Dataset& data,
            const int label,
            PlotGroup& group
        )
        {
            for (const auto& [x, target] : data)
            {
                if (target != label) continue;

                ++position;

                // gamma = target * distance
                // donc distance = target * gamma, car target vaut -1 ou +1.
                const double distance = target * perceptron.stability(x, target);

                group.indices.push_back(static_cast<double>(position));
                group.distances.push_back(distance);
            }
        };

        // Ordre : train puis test ; mines puis roches dans chaque ensemble.
        collect(learn_data, +1, train_mines);
        collect(learn_data, -1, train_rocks);

        const double separation = static_cast<double>(position) + 0.5;

        collect(test_data, +1, test_mines);
        collect(test_data, -1, test_rocks);

        // Bornes verticales pour tracer la séparation train/test.
        double y_min = 0.0;
        double y_max = 0.0;

        for (const PlotGroup* group :
             {&train_mines, &train_rocks, &test_mines, &test_rocks})
        {
            for (const double distance : group->distances)
            {
                if (distance < y_min) y_min = distance;

                if (distance > y_max) y_max = distance;
            }
        }

        const double padding = y_max > y_min ? 0.1 * (y_max - y_min) : 0.1;

        y_min -= padding;
        y_max += padding;

        matplot::figure();
        matplot::hold(matplot::on);

        // Couleur = classe et symbole = ensemble.
        matplot::plot(train_mines.indices, train_mines.distances, "bo");
        matplot::plot(train_rocks.indices, train_rocks.distances, "ro");
        matplot::plot(test_mines.indices, test_mines.distances, "bx");
        matplot::plot(test_rocks.indices, test_rocks.distances, "rx");

        // Hyperplan : distance signée nulle.
        matplot::plot(
            vector{0.0, static_cast<double>(position) + 1.0},
            vector{0.0, 0.0},
            "k--"
        );

        // Séparation visuelle entre train et test.
        matplot::plot(
            vector{separation, separation},
            vector{y_min, y_max},
            "k:"
        );

        matplot::legend({
                "Train : Mine (+1)",
                "Train : Roche (-1)",
                "Test : Mine (+1)",
                "Test : Roche (-1)",
                "Hyperplan : d = 0",
                "Separation train/test"
            }
        );

        matplot::xlabel("Exemples ordonnes par ensemble puis par classe");
        matplot::ylabel("Distance signee (w.x + b) / ||w||");
        matplot::title("Repartition des donnees SONAR par rapport a l'hyperplan");

        matplot::xlim({0.0, static_cast<double>(position) + 1.0});
        matplot::ylim({y_min, y_max});
        matplot::grid(matplot::on);

        matplot::hold(matplot::off);
        matplot::save(filename);
    }

    matplot::figure();
    matplot::hold(matplot::on);
    matplot::plot(indices, gammas, "bo");
    matplot::plot(vector{0.0, static_cast<double>(test_data.size()) + 1.0},
                  vector{0.0, 0.0}, "k--");
    matplot::xlabel("Exemple");
    matplot::ylabel("Stabilite gamma = tau * (w.x + b) / ||w||");
    matplot::grid(matplot::on);
    matplot::hold(matplot::off);
    matplot::save("stabilites_" + filename);
}


void validate_epochs(
    const Dataset& learn,
    const Dataset& test,
    const size_t epochs,
    const Perceptron& perceptron
)
{
    cout << "Epoques effectuees : " << epochs << endl;
    cout << "Ea = " << 100.0 * error_rate(perceptron, learn)
        << " %" << endl;
    cout << "Eg = " << 100.0 * error_rate(perceptron, test)
        << " %" << endl;
}

int main()
{
    const SonarDataset sonar = get_dataset();
    ofstream details("details.txt");
    if (!details) throw runtime_error("Impossible de creer details.txt");
    details << setprecision(17);

    const Dataset& learn_data = sonar.train;
    const Dataset& test_data = sonar.test;
    const Dataset& all_data = sonar.complete;

    // permet de vérifier que les datasets sont loaded correctement
    cout << "Train   : " << learn_data.size() << endl;
    cout << "Test    : " << test_data.size() << endl;
    cout << "Complet : " << all_data.size() << endl;

    auto initial = Perceptron(60, 0.6, 1.0, learn_data);

    vector<vector<double>> test_x;
    vector<int> test_y;

    for (const auto& [x, y] : test_data)
    {
        test_x.push_back(x);
        test_y.push_back(y);
    }

    constexpr size_t max_epochs = 1000;
    constexpr double deltabeta = 0.01;
    constexpr double rapport = 3.0; // beta_plus / beta_moins

    // une température
    Perceptron simple = initial;
    auto simple_epochs = simple.learn(Perceptron::MIMIMERROR, 0.5, deltabeta, max_epochs);

    cout << endl << "Minimerror — une temperature" << endl;
    validate_epochs(learn_data, test_data, simple_epochs, simple);
    print_weights(cout, simple.get_weights(), simple.get_bias());
    draw_stability(test_data, learn_data, simple, "minimerror_simple.png");

    // deux températures
    ofstream fichier("poids_minimerror_double.txt");
    if (!fichier) throw runtime_error("Impossible d'ouvrir le fichier des poids");

    vector<double> betas;
    vector<vector<double>> courbes(test_x.size()); // Une courbe par exemple du test

    ofstream resultats_double("resultats_minimerror_double.txt");

    if (!resultats_double)
        throw runtime_error("Impossible de creer le fichier de resultats");

    resultats_double << setprecision(17);

    for (int beta = 1; beta <= 10; ++beta)
    {
        Perceptron modele = initial; // point de départ pour chaque essai
        auto model_epochs = modele.learn(Perceptron::MINIMERROR_DOUBLE, beta, deltabeta, max_epochs, rapport);

        cout << endl << "Minimerror deux temperatures, beta+ initial = " << beta << endl;
        validate_epochs(learn_data, test_data, model_epochs, modele);

        fichier << endl << "beta+ initial = " << beta << ", rapport = " << rapport << endl;
        print_weights(fichier, modele.get_weights(), modele.get_bias());

        resultats_double << endl << "Beta+ initial = " << beta << " ; rapport = " << rapport << endl;
        resultats_double << "Ea = " << 100.0 * error_rate(modele, learn_data) << endl;
        resultats_double << "Eg = " << 100.0 * error_rate(modele, test_data) << endl;
        print_stabilities(resultats_double, modele, test_data);

        betas.push_back(beta);
        for (size_t i = 0; i < test_x.size(); ++i) courbes[i].push_back(modele.stability(test_x[i], test_y[i]));
    }

    matplot::figure();
    matplot::hold(matplot::on);

    for (const auto& courbe : courbes) matplot::plot(betas, courbe);

    matplot::plot(vector{1.0, 10.0}, vector{0.0, 0.0}, "k--");
    matplot::xlabel("Beta+ initial");
    matplot::ylabel("Stabilite des exemples du test");
    matplot::xlim({1.0, 10.0});
    matplot::grid(matplot::on);
    matplot::hold(matplot::off);
    matplot::save("stabilites_minimerror_double.png");
}

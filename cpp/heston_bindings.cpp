#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "quant/heston.hpp"
#include "quant/heston_analytical.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_heston_cpp, m)
{
    m.doc() = "C++ Heston analytical pricing reference engine";

    py::class_<quant::HestonParameters>(m, "HestonParameters")
        .def(
            py::init<double, double, double, double, double>(),
            py::arg("initial_variance"),
            py::arg("mean_reversion_rate"),
            py::arg("long_run_variance"),
            py::arg("volatility_of_variance"),
            py::arg("correlation"))
        .def_readwrite(
            "initial_variance",
            &quant::HestonParameters::initial_variance)
        .def_readwrite(
            "mean_reversion_rate",
            &quant::HestonParameters::mean_reversion_rate)
        .def_readwrite(
            "long_run_variance",
            &quant::HestonParameters::long_run_variance)
        .def_readwrite(
            "volatility_of_variance",
            &quant::HestonParameters::volatility_of_variance)
        .def_readwrite(
            "correlation",
            &quant::HestonParameters::correlation);

    m.def(
        "heston_call",
        &quant::heston_european_call,
        py::arg("spot"),
        py::arg("strike"),
        py::arg("rate"),
        py::arg("dividend_yield"),
        py::arg("maturity"),
        py::arg("parameters"),
        py::arg("integration_steps") = 10000,
        py::arg("integration_upper") = 200.0,
        "Calculate a European call price using the C++ Heston engine.");

    m.def(
        "heston_put",
        &quant::heston_european_put,
        py::arg("spot"),
        py::arg("strike"),
        py::arg("rate"),
        py::arg("dividend_yield"),
        py::arg("maturity"),
        py::arg("parameters"),
        py::arg("integration_steps") = 10000,
        py::arg("integration_upper") = 200.0,
        "Calculate a European put price using the C++ Heston engine.");

    m.def(
        "heston_call_batch",
        [](
            py::array_t<double,
                py::array::c_style | py::array::forcecast> features,
            std::size_t integration_steps,
            double integration_upper)
        {
            const py::buffer_info info = features.request();

            if (info.ndim != 2 || info.shape[1] != 9) {
                throw std::invalid_argument(
                    "Features must have shape (n_samples, 9).");
            }

            const auto n_samples =
                static_cast<std::size_t>(info.shape[0]);

            if (n_samples == 0) {
                throw std::invalid_argument(
                    "Feature matrix must contain at least one sample.");
            }

            const auto* data =
                static_cast<const double*>(info.ptr);

            std::vector<quant::HestonCallInput> inputs;
            inputs.reserve(n_samples);

            for (std::size_t i = 0; i < n_samples; ++i) {
                const double* row = data + i * 9;

                for (std::size_t j = 0; j < 9; ++j) {
                    if (!std::isfinite(row[j])) {
                        throw std::invalid_argument(
                            "Features must contain only finite values.");
                    }
                }

                const double spot = std::exp(row[0]);

                if (!std::isfinite(spot) || spot <= 0.0) {
                    throw std::invalid_argument(
                        "Log-moneyness produces an invalid spot price.");
                }

                inputs.push_back({
                    spot,
                    1.0,
                    row[2],
                    row[3],
                    row[1],
                    quant::HestonParameters{
                        row[4], row[5], row[6], row[7], row[8]}
                });
            }

            std::vector<double> prices;

            {
                py::gil_scoped_release release;
                prices = quant::heston_european_call_batch(
                    inputs,
                    integration_steps,
                    integration_upper);
            }

            py::array_t<double> result(n_samples);
            auto output = result.mutable_unchecked<1>();

            for (std::size_t i = 0; i < n_samples; ++i) {
                output(i) = prices[i];
            }

            return result;
        },
        py::arg("features"),
        py::arg("integration_steps") = 10000,
        py::arg("integration_upper") = 200.0,
        "Price a batch of normalized-strike European Heston calls.");
}

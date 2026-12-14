#include <pybind11/pybind11.h>

#include "quant/heston.hpp"
#include "quant/heston_analytical.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_heston_cpp, m)
{
    m.doc() = "C++ Heston analytical pricing reference engine";

    py::class_<quant::HestonParameters>(m, "HestonParameters")
        .def(
            py::init<
                double,
                double,
                double,
                double,
                double
            >(),
            py::arg("initial_variance"),
            py::arg("mean_reversion_rate"),
            py::arg("long_run_variance"),
            py::arg("volatility_of_variance"),
            py::arg("correlation")
        )
        .def_readwrite(
            "initial_variance",
            &quant::HestonParameters::initial_variance
        )
        .def_readwrite(
            "mean_reversion_rate",
            &quant::HestonParameters::mean_reversion_rate
        )
        .def_readwrite(
            "long_run_variance",
            &quant::HestonParameters::long_run_variance
        )
        .def_readwrite(
            "volatility_of_variance",
            &quant::HestonParameters::volatility_of_variance
        )
        .def_readwrite(
            "correlation",
            &quant::HestonParameters::correlation
        );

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
        "Calculate a European call price using the C++ Heston engine."
    );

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
        "Calculate a European put price using the C++ Heston engine."
    );
}

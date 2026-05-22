#ifndef ROCBLAS_TEST_COMMON_TERMINAL_REPORT_HPP_
#define ROCBLAS_TEST_COMMON_TERMINAL_REPORT_HPP_

#include <iomanip>
#include <iostream>
#include <string>

namespace rocblas_test {

struct TerminalReport {
  std::string operator_name;
  std::string level;
  std::string precision;
  std::string variant;
  std::string size;
  double elapsed_ms = 0.0;
  double gflops = 0.0;
  double relative_error = 0.0;
  bool passed = false;

  TerminalReport() = default;

  TerminalReport(const std::string& operator_name_value,
                 double elapsed_ms_value,
                 double gflops_value,
                 double relative_error_value,
                 bool passed_value)
      : operator_name(operator_name_value),
        elapsed_ms(elapsed_ms_value),
        gflops(gflops_value),
        relative_error(relative_error_value),
        passed(passed_value) {}

  TerminalReport(const std::string& operator_name_value,
                 const std::string& level_value,
                 const std::string& precision_value,
                 const std::string& variant_value,
                 const std::string& size_value,
                 double elapsed_ms_value,
                 double gflops_value,
                 double relative_error_value,
                 bool passed_value)
      : operator_name(operator_name_value),
        level(level_value),
        precision(precision_value),
        variant(variant_value),
        size(size_value),
        elapsed_ms(elapsed_ms_value),
        gflops(gflops_value),
        relative_error(relative_error_value),
        passed(passed_value) {}
};

inline void print_terminal_report(const TerminalReport& report, std::ostream& out = std::cout) {
  out << "operator=" << report.operator_name << '\n'
      << "level=" << report.level << '\n'
      << "precision=" << report.precision << '\n'
      << "variant=" << report.variant << '\n'
      << "size=" << report.size << '\n'
      << "elapsed_ms=" << std::fixed << std::setprecision(6) << report.elapsed_ms << '\n'
      << "gflops=" << std::fixed << std::setprecision(6) << report.gflops << '\n'
      << "relative_error=" << std::scientific << std::setprecision(6) << report.relative_error << '\n'
      << "status=" << (report.passed ? "pass" : "fail") << '\n';
}

}  // namespace rocblas_test

#endif  // ROCBLAS_TEST_COMMON_TERMINAL_REPORT_HPP_

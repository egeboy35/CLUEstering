/// @file get_device.hpp
/// @brief Provides a function to get an alpaka device by its index
/// @authors Simone Balducci, Felice Pantaleo, Marco Rovere, Wahid Redjeb, Aurora Perego, Francesco Giacomini

#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/core/detail/defines.hpp"
#include <alpaka/alpaka.hpp>
#include <concepts>
#include <stdexcept>
#include <string>
#include <utility>

CLUE_NAMESPACE_BEGIN

namespace detail {

  // Throws std::out_of_range if the index does not correspond to an available device.
  // It is checked here because alpaka would interpret a negative index as a large unsigned one.
  template <std::integral TIdx>
  inline void check_device_index(TIdx device_id) {
    const auto n_devices = alpaka::getDevCount(clue::Platform{});
    if (std::cmp_less(device_id, 0) || std::cmp_greater_equal(device_id, n_devices)) {
      throw std::out_of_range("Invalid device index " + std::to_string(device_id) +
                              ", the number of available devices is " + std::to_string(n_devices));
    }
  }

}  // namespace detail

/// @brief Get the alpaka device corresponding to a given index
///
/// @param device_id The index of the device
/// @return The alpaka device corresponding to the given index
/// @throws std::out_of_range If there is no device with the given index
inline clue::Device get_device(uint32_t device_id) {
  detail::check_device_index(device_id);
  return alpaka::getDevByIdx(clue::Platform{}, device_id);
}

CLUE_NAMESPACE_END

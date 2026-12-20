#pragma once

#include <Eigen/Dense>

template <typename T>
T interpolate_2x2_bilinear(const Eigen::Array<T, 2, 2> in, const Eigen::Vector<float, 2> uv)
{
    const float u = uv(0);
    const float v = uv(1);
    return in(0, 0) * (1 - u) * (1 - v) + 
           in(0, 1) * u * (1 - v) + 
           in(1, 0) * (1 - u) * v + 
           in(1, 1) * u * v;
}

template <typename T>
T interpolate_2x2_bilinear(T x00, T x01, T x10, T x11, float u, float v)
{
    return x00 * (1 - u) * (1 - v) + 
           x01 * u * (1 - v) + 
           x10 * (1 - u) * v + 
           x11 * u * v;
}

template <typename Derived>
typename Derived::Scalar interpolate_bilinear(const Eigen::DenseBase<Derived> &img, const Eigen::Vector<float, 2> uv)
{
    const float u = uv(0);
    const float v = uv(1);
    const float u_i = std::floor(u);
    const float v_i = std::floor(v);
    const float u_f = u - u_i;
    const float v_f = v - v_i;
    Eigen::Array<float, 2, 2> block = img.template block<2, 2>(v_i, u_i);
    return interpolate_2x2_bilinear(block, {u_f, v_f});
}

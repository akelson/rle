#include "imgproc/interpolation.h"

Eigen::Vector<float, 2> transform_perspective(const Eigen::Vector<float, 2> &uv, const Eigen::Matrix<float, 3, 3> &H)
{
    return (H * uv.homogeneous()).hnormalized();
}

template <typename Derived1, typename Derived2>
void warp_perspective(const Eigen::ArrayBase<Derived1> &img_in, Eigen::ArrayBase<Derived2> &img_out, const Eigen::Matrix<float, 3, 3> &H)
{
    for (int i = 0; i < img_out.rows(); i++)
    {
        for (int j = 0; j < img_out.cols(); j++)
        {
            Eigen::Vector<float, 2> uv = {j, i};
            Eigen::Vector<float, 2> uv_warped = transform_perspective(uv, H);
            img_out(i, j) = interpolate_bilinear(img_in.derived(), uv_warped);
        }
    }
}
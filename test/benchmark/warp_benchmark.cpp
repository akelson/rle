#include <benchmark/benchmark.h>
#include <Eigen/Dense>
#include "imgproc/common.h"
#include "imgproc/interpolation.h"
#include "imgproc/warp_image.h"

using ::benchmark::DoNotOptimize;
using Eigen::RowMajor;
using Eigen::ColMajor;
using Eigen::Dynamic;
using Eigen::Array;
using Eigen::Matrix;

static void BM_interpolation_2x2(benchmark::State &state)
{
    ImArray<float> img_in(100, 100);
    for (auto _ : state)
    {
        for (int i = 0; i <= img_in.rows(); i++)
        {
            for (int j = 0; j <= img_in.cols(); j++)
            {
                float u = i / img_in.cols();
                float v = j / img_in.rows();
                float result = interpolate_2x2_bilinear<float>(img_in.block<2, 2>(i, j), {u, v});
                DoNotOptimize(result);
            }
        }
    }
}

static void BM_interpolation_2x2_1(benchmark::State &state)
{
    ImArray<float> img_in(100, 100);
    for (auto _ : state)
    {
        for (int i = 0; i <= img_in.rows(); i++)
        {
            for (int j = 0; j <= img_in.cols(); j++)
            {
                float u = i / img_in.cols();
                float v = j / img_in.rows();
                float x00 = img_in(i, j);
                float x01 = img_in(i, j + 1);
                float x10 = img_in(i + 1, j);
                float x11 = img_in(i + 1, j + 1);
                float result = interpolate_2x2_bilinear<float>(x00, x01, x10, x11, u, v);
                DoNotOptimize(result);
            }
        }
    }
}

static void BM_rm_image_access(benchmark::State &state)
{
    ImArray<float> img(state.range(0), state.range(0));
    float sum = 0;
    for (auto _ : state)
    {
        for (int i = 0; i < img.rows(); i++)
        {
            for (int j = 0; j < img.cols(); j++)
            {
                sum += img(i, j);
            }
        }
    }
    DoNotOptimize(sum);
}

static void BM_cm_image_access(benchmark::State &state)
{
    ImArray<float> img(state.range(0), state.range(0));
    float sum = 0;
    for (auto _ : state)
    {
        for (int j = 0; j < img.cols(); j++)
        {
            for (int i = 0; i < img.rows(); i++)
            {
                sum += img(i, j);
            }
        }
    }
    DoNotOptimize(sum);
}

static void BM_reduce_2x2_rm(benchmark::State &state)
{
    const ImArray<float> img_in(state.range(0) + 1, state.range(0) + 1);
    ImArray<float> img_out(state.range(0), state.range(0));

    float sum = 0;
    for (auto _ : state)
    {
        for (int i = 0; i < img_out.rows(); i++)
        {
            for (int j = 0; j < img_out.cols(); j++)
            {
                img_out(i, j) = (img_in(i, j) + img_in(i + 1, j) + img_in(i, j + 1) + img_in(i + 1, j + 1));
            }
        }
    }
}

static void BM_reduce_2x2_cm(benchmark::State &state)
{
    const Array<float, Dynamic, Dynamic, ColMajor> img_in(state.range(0) + 1, state.range(0) + 1);
    ImArray<float> img_out(state.range(0), state.range(0));

    float sum = 0;
    for (auto _ : state)
    {
        for (int i = 0; i < img_out.rows(); i++)
        {
            for (int j = 0; j < img_out.cols(); j++)
            {
                img_out(i, j) = (img_in(i, j) + img_in(i + 1, j) + img_in(i, j + 1) + img_in(i + 1, j + 1));
            }
        }
    }
}

static void BM_reduce_2x2_cm_blocks(benchmark::State &state)
{
    const Array<float, Dynamic, Dynamic, ColMajor> img_in(state.range(0) + 1, state.range(0) + 1);
    ImArray<float> img_out(state.range(0), state.range(0));

    static constexpr size_t BLOCK_SIZE = 100;

    ImArray<float> block_in(BLOCK_SIZE + 1, BLOCK_SIZE + 1);
    ImArray<float> block_out(BLOCK_SIZE, BLOCK_SIZE);

    float sum = 0;
    for (auto _ : state)
    {
        for (int block_i = 0; block_i < img_out.rows() / BLOCK_SIZE; block_i++)
        {
            for (int block_j = 0; block_j < img_out.cols() / BLOCK_SIZE; block_j++)
            {
                block_in = img_in.block(block_i * BLOCK_SIZE, block_j * BLOCK_SIZE, BLOCK_SIZE + 1, BLOCK_SIZE + 1);
                for (int i = 0; i < block_out.rows(); i++)
                {
                    for (int j = 0; j < block_out.cols(); j++)
                    {
                        block_out(i, j) = (block_in(i, j) + block_in(i + 1, j) + block_in(i, j + 1) + block_in(i + 1, j + 1));
                    }
                }
                img_out.block(block_i * BLOCK_SIZE, block_j * BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE) = block_out;
            }
        }
    }
}

static void BM_warp_perspective_patch(benchmark::State &state)
{
    const Array<float, Dynamic, Dynamic, ColMajor> img_in(state.range(0), state.range(0));
    ImArray<float> img_out(50, 50);

    Matrix <float, 3, 3> H
    {
        {1, 0, static_cast<float>(img_in.cols()) / 2},
        {0, 1, static_cast<float>(img_in.rows()) / 2},
        {0, 0, 1}
    };

    float angle = 3.14159 * 45.f/180;
    float cos_angle = cos(angle);
    float sin_angle = sin(angle);

    Matrix <float, 3, 3> rot
    {
        {cos_angle, -sin_angle, 0},
        {sin_angle, cos_angle, 0},
        {0, 0, 1}
    };
    H = H * rot;

    float sum = 0;
    for (auto _ : state)
    {
        warp_perspective(img_in, img_out, H);
    }
}

BENCHMARK(BM_interpolation_2x2);
BENCHMARK(BM_interpolation_2x2_1);
//BENCHMARK(BM_rm_image_access)->DenseRange(100, 3000, 100);
//BENCHMARK(BM_cm_image_access)->DenseRange(100, 3000, 100);
BENCHMARK(BM_reduce_2x2_rm)->DenseRange(100, 2000, 100);
BENCHMARK(BM_reduce_2x2_cm)->DenseRange(100, 2000, 100);
BENCHMARK(BM_reduce_2x2_cm_blocks)->DenseRange(100, 2000, 100);
BENCHMARK(BM_warp_perspective_patch)->DenseRange(1000, 4000, 100);
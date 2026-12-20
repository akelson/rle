#include "imgproc/image.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#if 0
TEST(Image, instantiate)
{
    Image<uint8_t, uint16_t, float> variant;
    Image<const uint8_t, const uint16_t, const float> const_variant;
    Image<uint8_t> uint8_image;
}
#endif

#define DISP(x) std::cout << #x ": " << std::endl << x << std::endl;

TEST(Image, foo)
{
    const auto im1 = ImArray<uint8_t>::Random(3, 2);
    ImArray<uint8_t> im2(3, 2);
    ImArray<uint8_t> im3;

    ImArrayRef<uint8_t> ref2(im2);
    ref2 = im1;
    DISP(ref2);

    ImArrayRef<uint8_t> ref3(im3);
    ref3 = im1;
    DISP(ref3);
}

TEST(Image, uint8_t)
{
    ImArray<uint8_t> rand = ImArray<uint8_t>::Random(3, 2);

    Image<EigenResourceType<ImArray<uint8_t>>, float, uint8_t> im1;
    Image<EigenResourceType<ImArray<float>>, float, uint8_t> im2;
    im1.resource().array().resizeLike(rand);
    im2.resource().array().resizeLike(rand);

    im1.resource().array() = rand;

    std::visit([](auto &&im1, auto &&im2){
        im2 = im1.template cast<std::decay_t<decltype(im2(0, 0))>>();
        DISP(im1);
        DISP(im2);
    }, im1.ref(), im2.ref());
}
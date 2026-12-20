#include <Eigen/Dense>
#include <memory>
#include <variant>
#include <span>

template <typename T>
concept PixelType = (std::same_as<T, uint8_t> || std::same_as<T, uint16_t> || std::same_as<T, float>);

template <PixelType T>
using ImArray = Eigen::Array<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template <PixelType T>
using ImArrayMap = Eigen::Map<ImArray<T>>;

template <PixelType T>
using ImArrayRef = Eigen::Ref<ImArray<T>>;

template <PixelType T>
using ImArrayConstRef = Eigen::Ref<const ImArray<T>>;

template <PixelType... PxTypes>
using ImArrayVariant = std::variant<ImArray<PxTypes>...>;

template <PixelType... PxTypes>
using ImArrayRefVariant = std::variant<ImArrayRef<PxTypes>...>;

template <PixelType... PxTypes>
using ImArrayConstRefVariant = std::variant<ImArrayConstRef<PxTypes>...>;

template <PixelType T>
struct SharedArray
{
    std::shared_ptr<ImArray<T>> array;
};

template <PixelType T>
struct MappedArray
{
    ImArrayMap<T> array;
};

template <typename... PxTypes>
class ImageBase
{
    virtual ImArrayConstRefVariant<PxTypes...> ref() const = 0;
    virtual ImArrayRefVariant<PxTypes...> ref() = 0;
};

template <typename ImageResourceType, PixelType... PxTypes>
class Image : public ImageBase<PxTypes...>
{
public:
    ImArrayConstRefVariant<PxTypes...> ref() const
    {
        return resource_.array();
    }

    ImArrayRefVariant<PxTypes...> ref()
    {
        return resource_.array();
    }

    ImageResourceType &resource() { return resource_; }

private:
    ImageResourceType resource_;
};

template <typename T>
class EigenResourceType
{
public:
    const T &array() const {return array_; }
    T &array() {return array_; }
private:
    T array_;
};

#if 0
template <typename T>
struct PixelInfo
{
    std::shared_ptr<std::span<T>> shared_buffer;
    ImArrayMap<T> map;
};

#endif
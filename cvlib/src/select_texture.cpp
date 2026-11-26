/* Texture segmentation using Gabor filters.
 * @file
 * @date 2018-09-18
 * @author Anonymous
 */

#include "cvlib.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace
{
struct descriptor : public std::vector<double>
{
    using std::vector<double>::vector;
    descriptor operator-(const descriptor& right) const
    {
        descriptor temp = *this;
        for (size_t i = 0; i < temp.size(); ++i)
        {
            temp[i] -= right[i];
        }
        return temp;
    }

    double norm_l2_squared() const
    {
        double res = 0.0;
        for (auto v : *this)
        {
            res += v * v;
        }
        return res;
    }
};

// сумма значений внутри окна roi интегрального изображения integral
double rectangleSum(const cv::Mat& integral, const cv::Rect& roi)
{
    const double* top = integral.ptr<double>(roi.y);
    const double* bottom = integral.ptr<double>(roi.y + roi.height);
    return bottom[roi.x + roi.width] - bottom[roi.x] - top[roi.x + roi.width] + top[roi.x];
}

void calculateDescriptor(const cv::Mat& sum, const cv::Mat& sqsum, const cv::Rect& roi, descriptor& descr)
{
    const double area = static_cast<double>(roi.width) * roi.height;
    const double mean = rectangleSum(sum, roi) / area;
    const double variance = rectangleSum(sqsum, roi) / area - mean * mean;
    descr.resize(2);
    descr[0] = mean;
    descr[1] = std::sqrt(std::max(0.0, variance));
}
} // namespace

namespace cvlib
{
cv::Mat select_texture(const cv::Mat& image, const cv::Rect& roi, double eps)
{
    const int kernel_size = 2 * (std::min(roi.height, roi.width) / 4) + 1;
    const int scan_width = image.cols - roi.width + 1;
    const int scan_height = image.rows - roi.height + 1;
    cv::Rect baseROI = roi - roi.tl();

    cv::Mat distance_squared = cv::Mat::zeros(scan_height, scan_width, CV_64F);
    cv::Mat response, sum, sqsum;
    descriptor reference(2), test(2), difference(2);
    const double gm = 0.5;
    const double eps_squared = eps * eps;

    for (auto sig = 5; sig <= 15; sig += 5)
    {
        for (int angle = 0; angle < 4; ++angle)
        {
            const double th = angle * CV_PI / 4;
            for (int lm = 5; lm <= 10; lm += 5)
            {
                cv::Mat kernel = cv::getGaborKernel(cv::Size(kernel_size, kernel_size), sig, th, lm, gm);
                cv::filter2D(image, response, CV_64F, kernel);
                cv::integral(response, sum, sqsum, CV_64F, CV_64F);
                calculateDescriptor(sum, sqsum, roi, reference);

                for (int y = 0; y < scan_height; ++y)
                {
                    double* distances = distance_squared.ptr<double>(y);
                    for (int x = 0; x < scan_width; ++x)
                    {
                        if (distances[x] > eps_squared) continue;

                        auto curROI = baseROI + cv::Point(x, y);
                        calculateDescriptor(sum, sqsum, curROI, test);
                        difference[0] = test[0] - reference[0];
                        difference[1] = test[1] - reference[1];
                        distances[x] += difference.norm_l2_squared();
                    }
                }
            }
        }
    }

    cv::Mat res = cv::Mat::zeros(image.size(), CV_8UC1);

    for (int y = 0; y < scan_height; ++y)
    {
        const double* distances = distance_squared.ptr<double>(y);

        for (int x = 0; x < scan_width; ++x)
        {
            if (std::sqrt(distances[x]) <= eps)
            {
                const cv::Rect current_roi(x, y, roi.width, roi.height);
                res(current_roi).setTo(255);
            }
        }
    }

    return res;
}
} // namespace cvlib

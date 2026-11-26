/* Mean background subtraction algorithm implementation.
 * @file
 * @date 2018-09-18
 * @author Anonymous
 */

#include "cvlib.hpp"

namespace cvlib
{
void motion_segmentation::apply(cv::InputArray _image, cv::OutputArray _fgmask, double learningRate)
{
    const cv::Mat image = _image.getMat();

    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

    cv::Mat current;
    gray.convertTo(current, CV_32F);

    if (bg_model_.empty())
    {
        current.copyTo(bg_model_);
        _fgmask.create(current.size(), CV_8UC1);
        _fgmask.setTo(cv::Scalar(0));
        return;
    }

    cv::Mat difference;
    cv::absdiff(current, bg_model_, difference);
    cv::compare(difference, cv::Scalar(threshold_), _fgmask, cv::CMP_GT);

    cv::accumulateWeighted(current, bg_model_, learningRate);
}
} // namespace cvlib

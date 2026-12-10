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
    cv::Mat current;
    cv::cvtColor(_image, current, cv::COLOR_BGR2GRAY);
    current.convertTo(current, CV_32F);

    if (bg_model_.empty())
        current.copyTo(bg_model_);

    cv::Mat difference;
    cv::absdiff(current, bg_model_, difference);
    cv::compare(difference, cv::Scalar(threshold_), _fgmask, cv::CMP_GT);

    cv::accumulateWeighted(current, bg_model_, learningRate);
}
} // namespace cvlib

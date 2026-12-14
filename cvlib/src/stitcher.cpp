#include "cvlib.hpp"
#include <algorithm>
#include <cmath>

namespace cvlib
{
// FAST can return many neighbouring pixels. Keep one strong corner per cell
// to limit the cost of the exhaustive descriptor matcher.
static void selectCorners(const cv::Mat& frame, std::vector<cv::KeyPoint>& points)
{
    cv::Mat gray, score;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::cornerMinEigenVal(gray, score, 3);
    const int cell = std::max(12, std::max(frame.cols, frame.rows) / 50);
    const int cols = (frame.cols + cell - 1) / cell;
    std::vector<cv::KeyPoint> best(cols * ((frame.rows + cell - 1) / cell));
    for (const auto& p : points)
    {
        const int x = cvRound(p.pt.x), y = cvRound(p.pt.y);
        auto& q = best[(y / cell) * cols + x / cell];
        if (score.at<float>(y, x) > q.response)
        {
            q = p;
            q.response = score.at<float>(y, x);
        }
    }
    points.clear();
    for (const auto& p : best)
        if (p.response > 0)
            points.push_back(p);
}

bool Stitcher::addFrame(const cv::Mat& frame)
{
    if (frame.empty() || frame.type() != CV_8UC3 || frame.cols < 32 || frame.rows < 32)
        return false;

    auto detector = corner_detector_fast::create();
    std::vector<cv::KeyPoint> points;
    cv::Mat descriptors;
    detector->detect(frame, points);
    selectCorners(frame, points);
    detector->compute(frame, points, descriptors);
    const int minMatches = 10;
    if (descriptors.rows < minMatches)
        return false;

    if (pano_.empty())
    {
        pano_ = frame.clone();
        mask_ = cv::Mat(frame.size(), CV_8U, cv::Scalar(255));
        lastToPano_ = cv::Mat::eye(3, 3, CV_64F);
        lastPoints_.swap(points);
        lastDescriptors_ = descriptors;
        return true;
    }

    descriptor_matcher matcher(1.25f);
    std::vector<cv::DMatch> matches;
    matcher.match(descriptors, lastDescriptors_, matches);
    std::vector<cv::Point2f> current, previous;
    for (const auto& m : matches)
    {
        current.push_back(points[m.queryIdx].pt);
        previous.push_back(lastPoints_[m.trainIdx].pt);
    }
    if (static_cast<int>(matches.size()) < minMatches)
        return false;

    cv::Mat inliers;
    cv::Mat H = cv::findHomography(current, previous, cv::RANSAC, 3.0, inliers);
    if (H.empty() || cv::countNonZero(inliers) < std::max(minMatches, inliers.rows / 3))
        return false;

    if (!cv::checkRange(H) || std::abs(H.at<double>(2, 2)) < 1e-8)
        return false;
    H /= H.at<double>(2, 2);
    // Avoid subpixel drift when most inliers agree on an exact translation.
    const cv::Point2f delta(cvRound(H.at<double>(0, 2)), cvRound(H.at<double>(1, 2)));
    int votes = 0;
    for (int i = 0; i < inliers.rows; ++i)
        if (inliers.at<uchar>(i) && previous[i] - current[i] == delta)
            ++votes;
    if (votes >= 0.8 * cv::countNonZero(inliers))
        H = (cv::Mat_<double>(3, 3) << 1, 0, delta.x, 0, 1, delta.y, 0, 0, 1);

    // Current frame -> previous frame -> existing panorama.
    cv::Mat transform = lastToPano_ * H;
    const float w = static_cast<float>(frame.cols), h = static_cast<float>(frame.rows);
    std::vector<cv::Point2f> corners = {{0, 0}, {w, 0}, {w, h}, {0, h}};
    cv::perspectiveTransform(corners, corners, transform);
    for (const auto& p : corners)
        if (!(std::abs(p.x) < 32000 && std::abs(p.y) < 32000))
            return false;
    const double area = cv::contourArea(corners, true);
    if (!cv::isContourConvex(corners) || area < 0.25 * w * h || area > 4 * w * h)
        return false;

    // Include negative coordinates when the panorama grows left or upwards.
    int left = 0, top = 0, right = pano_.cols, bottom = pano_.rows;
    for (const auto& p : corners)
    {
        left = std::min(left, cvRound(p.x));
        top = std::min(top, cvRound(p.y));
        right = std::max(right, cvRound(p.x));
        bottom = std::max(bottom, cvRound(p.y));
    }
    const cv::Rect bounds(left, top, right - left, bottom - top);
    if (bounds.width >= 32000 || bounds.height >= 32000 || bounds.area() > 25000000)
        return false;

    const cv::Mat shift = (cv::Mat_<double>(3, 3) <<
        1, 0, -bounds.x, 0, 1, -bounds.y, 0, 0, 1);
    transform = shift * transform;
    cv::Mat warped, valid;
    cv::warpPerspective(frame, warped, transform, bounds.size());
    cv::Mat white(frame.size(), CV_8U, cv::Scalar(255));
    cv::warpPerspective(white, valid, transform, bounds.size(), cv::INTER_NEAREST);

    // A separate mask keeps genuinely black objects in the panorama.
    const cv::Rect roi(-bounds.x, -bounds.y, pano_.cols, pano_.rows);
    cv::Mat overlap = valid(roi) & mask_;
    if (cv::countNonZero(overlap) < 0.05 * frame.total())
        return false;
    cv::Mat blended;
    cv::addWeighted(pano_, 0.5, warped(roi), 0.5, 0, blended);
    pano_.copyTo(warped(roi), mask_);
    blended.copyTo(warped(roi), overlap);
    cv::bitwise_or(valid(roi), mask_, valid(roi));

    pano_ = warped;
    mask_ = valid;
    lastToPano_ = transform;
    lastPoints_.swap(points);
    lastDescriptors_ = descriptors;
    return true;
}
} // namespace cvlib

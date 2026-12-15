#include "cvlib.hpp"
#include <algorithm>
#include <opencv2/core/hal/hal.hpp>

namespace cvlib
{
using Matches = std::vector<std::vector<cv::DMatch>>;

void descriptor_matcher::knnMatchImpl(cv::InputArray descriptors, Matches& matches, int k,
                                      cv::InputArrayOfArrays, bool compactResult)
{
    const cv::Mat query = descriptors.getMat();
    matches.clear();
    if (trainDescCollection.empty())
        return;

    const cv::Mat& train = trainDescCollection[0];
    CV_Assert(train.empty() || train.cols == query.cols);

    // RSSD needs two candidates even when k == 1.
    k = std::min(k, train.rows);
    const int top = std::min(train.rows, std::max(2, k));
    std::vector<cv::DMatch> candidates;
    candidates.reserve(train.rows);

    for (int i = 0; i < query.rows; ++i)
    {
        candidates.clear();
        for (int j = 0; j < train.rows; ++j)
        {
            const int ssd = cv::hal::normHamming(query.ptr(i), train.ptr(j), query.cols);
            candidates.emplace_back(i, j, 0, ssd);
        }

        std::partial_sort(candidates.begin(), candidates.begin() + top, candidates.end());
        if (train.rows >= 2 && candidates[1].distance > ratio_ * candidates[0].distance)
            matches.emplace_back(candidates.begin(), candidates.begin() + k);
        else if (!compactResult)
            matches.emplace_back();
    }
}

void descriptor_matcher::radiusMatchImpl(cv::InputArray descriptors, Matches& matches, float maxDistance,
                                         cv::InputArrayOfArrays masks, bool compactResult)
{
    knnMatchImpl(descriptors, matches, 1, masks, false);
    for (auto& row : matches)
        if (!row.empty() && row.front().distance > maxDistance)
            row.clear();

    if (compactResult)
        matches.erase(std::remove_if(matches.begin(), matches.end(),
                      [](const std::vector<cv::DMatch>& row) { return row.empty(); }), matches.end());
}
} // namespace cvlib

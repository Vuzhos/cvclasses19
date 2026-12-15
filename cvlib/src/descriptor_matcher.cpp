#include "cvlib.hpp"
#include <algorithm>
#include <opencv2/core/hal/hal.hpp>

namespace cvlib
{
using Matches = std::vector<std::vector<cv::DMatch>>;

void descriptor_matcher::knnMatchImpl(cv::InputArray descriptors, Matches& matches, int k, cv::InputArrayOfArrays, bool compactResult)
{
    const cv::Mat query = descriptors.getMat();
    matches.clear();
    for (const auto& train : trainDescCollection)
        CV_Assert(train.empty() || (train.type() == query.type() && train.cols == query.cols));

    std::vector<cv::DMatch> candidates;
    for (int i = 0; i < query.rows; ++i)
    {
        candidates.clear();
        for (int img = 0; img < static_cast<int>(trainDescCollection.size()); ++img)
        {
            const auto& train = trainDescCollection[img];
            for (int j = 0; j < train.rows; ++j)
            {
                const auto ssd = query.type() == CV_8U ? static_cast<float>(cv::hal::normHamming(query.ptr(i), train.ptr(j), query.cols)) :
                                                         static_cast<float>(cv::norm(query.row(i), train.row(j), cv::NORM_L2SQR));
                candidates.emplace_back(i, j, img, ssd);
            }
        }

const int n = static_cast<int>(candidates.size());
const int top = std::min(n, std::max(2, k));
std::partial_sort(candidates.begin(), candidates.begin() + top, candidates.end());
if (n >= 2 && candidates[1].distance > ratio_ * candidates[0].distance)
    matches.emplace_back(candidates.begin(), candidates.begin() + std::min(k, n));
else if (!compactResult)
    matches.emplace_back();
}
}

void descriptor_matcher::radiusMatchImpl(cv::InputArray descriptors, Matches& matches, float maxDistance, cv::InputArrayOfArrays masks, bool compactResult)
{
    knnMatchImpl(descriptors, matches, 1, masks, false);
    for (auto& row : matches)
        if (!row.empty() && row.front().distance > maxDistance)
            row.clear();

    if (compactResult)
        matches.erase(std::remove_if(matches.begin(), matches.end(), [](const std::vector<cv::DMatch>& row) { return row.empty(); }), matches.end());
}
} // namespace cvlib

#include "cvlib.hpp"
#include <algorithm>
#include <opencv2/core/hal/hal.hpp>

namespace cvlib
{
void descriptor_matcher::knnMatchImpl(cv::InputArray queryDescriptors, std::vector<std::vector<cv::DMatch>>& matches,
                                      int k, cv::InputArrayOfArrays, bool compactResult)
{
    matches.clear();
    const cv::Mat query = queryDescriptors.getMat();
    CV_Assert(k > 0);
    for (const auto& train : trainDescCollection)
        CV_Assert(train.empty() || (train.type() == query.type() && train.cols == query.cols));

    std::vector<cv::DMatch> candidates;
    for (int i = 0; i < query.rows; ++i)
    {
        candidates.clear();
        for (int img = 0; img < static_cast<int>(trainDescCollection.size()); ++img)
        {
            const cv::Mat& train = trainDescCollection[img];
            for (int j = 0; j < train.rows; ++j)
            {
                // For packed binary descriptors, bitwise SSD equals Hamming distance.
                const float ssd = query.type() == CV_8U
                    ? static_cast<float>(cv::hal::normHamming(query.ptr(i), train.ptr(j), query.cols))
                    : static_cast<float>(cv::norm(query.row(i), train.row(j), cv::NORM_L2SQR));
                candidates.emplace_back(i, j, img, ssd);
            }
        }

        // Even for k = 1 the ratio test needs the two closest candidates.
        const int count = std::min(k, static_cast<int>(candidates.size()));
        if (candidates.size() >= 2)
        {
            std::partial_sort(candidates.begin(), candidates.begin() + std::max(2, count), candidates.end());
            if (candidates[1].distance > ratio_ * candidates[0].distance)
            {
                matches.emplace_back(candidates.begin(), candidates.begin() + count);
                continue;
            }
        }
        if (!compactResult)
            matches.emplace_back();
    }
}

void descriptor_matcher::radiusMatchImpl(cv::InputArray queryDescriptors, std::vector<std::vector<cv::DMatch>>& matches,
                                         float maxDistance, cv::InputArrayOfArrays masks, bool compactResult)
{
    // Keep only the best unambiguous match per query, as required by RSSD.
    knnMatchImpl(queryDescriptors, matches, 1, masks, false);
    for (auto& row : matches)
        if (!row.empty() && row.front().distance > maxDistance)
            row.clear();

    if (compactResult)
        matches.erase(std::remove_if(matches.begin(), matches.end(),
                      [](const std::vector<cv::DMatch>& row) { return row.empty(); }), matches.end());
}
} // namespace cvlib

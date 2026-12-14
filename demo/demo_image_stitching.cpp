#include <cvlib.hpp>
#include <iostream>

int demo_image_stitching(int, char*[])
{
    cv::VideoCapture camera(0);
    if (!camera.isOpened())
    {
        std::cerr << "Cannot open camera\n";
        return -1;
    }

    cvlib::Stitcher stitcher;
    cv::Mat frame;
    cv::namedWindow("Camera");
    std::cout << "Space: add frame | Esc: exit\n";
    while (camera.read(frame))
    {
        cv::imshow("Camera", frame);
        const int key = cv::waitKey(20);
        if (key == 27)
            break;
        if (key != ' ')
            continue;

        if (!stitcher.addFrame(frame))
        {
            std::cout << "Frame rejected. Try more overlap and more detail.\n";
            continue;
        }

        cv::namedWindow("Panorama", cv::WINDOW_NORMAL);
        cv::imshow("Panorama", stitcher.panorama());
    }

    cv::destroyWindow("Camera");
    if (!stitcher.panorama().empty())
        cv::destroyWindow("Panorama");
    return 0;
}

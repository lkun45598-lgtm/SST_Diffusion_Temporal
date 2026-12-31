// Fractions skill score on a common set of valid native-grid cells.
#include <algorithm>
#include <vector>

// The first event field is the reference. Each forecast returns the FSS
// numerator and denominator separately so that both can be pooled by day.
extern "C" void fss(int height, int width, int count, int members, const int* idx,
                    const unsigned char* events, int scales, const int* widths, double* out) {
    const int stride = width + 1;
    std::vector<int> buf((height + 1) * stride);
    std::vector<double> reciprocal(scales * count), truth(scales * count);
    for (int k = -1; k < members; ++k) {
        // The first pass counts valid cells, including at the coastline.
        std::fill(buf.begin(), buf.end(), 0);
        for (int i = 0; i < count; ++i) {
            buf[idx[i] + idx[i] / width + stride + 1] = k < 0 ? 1 : events[k * count + i];
        }
        for (int y = 1; y <= height; ++y) {
            int* row = buf.data() + y * stride;
            int sum = 0;
            for (int x = 1; x <= width; ++x) {
                sum += row[x];
                row[x] = sum + row[x - stride];
            }
        }
        for (int j = 0; j < scales; ++j) {
            const int r = widths[j] / 2;
            double numerator = 0, denominator = 0;
            for (int i = 0; i < count; ++i) {
                const int y = idx[i] / width, x = idx[i] % width;
                const int ya = std::max(0, y - r) * stride;
                const int yb = std::min(height, y + r + 1) * stride;
                const int xa = std::max(0, x - r), xb = std::min(width, x + r + 1);
                const int loc = j * count + i;
                double q = buf[yb + xb] + buf[ya + xa] - buf[ya + xb] - buf[yb + xa];
                if (k < 0) {
                    reciprocal[loc] = 1. / q;
                    continue;
                }
                q *= reciprocal[loc];
                if (k == 0) {
                    truth[loc] = q;
                } else {
                    numerator += 2 * truth[loc] * q;
                    denominator += q * q + truth[loc] * truth[loc];
                }
            }
            if (k > 0) {
                auto offset = (static_cast<std::size_t>(k - 1) * scales + j) * 2;
                out[offset] = numerator;
                out[offset + 1] = denominator;
            }
        }
    }
}

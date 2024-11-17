#include <cub/cub.cuh>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <unordered_set>
#include <string>
#include <chrono>

constexpr size_t BLOCK_SIZE = 512;
constexpr uint TILE = 16;                 // similarity kernel block is TILE x TILE threads
constexpr uint SIMILARITY_TILE = 64;      // ...computing a SIMILARITY_TILE x SIMILARITY_TILE tile
constexpr uint ROW_BLOCK_SIZE = 256;      // one block per matrix row
constexpr uint COLUMN_CHUNK = 128;        // rows summed per thread in sumPositiveColumns



// Negative squared Euclidean distance between every pair of rows. Each 16x16 thread block
// computes a 64x64 tile of the matrix, each thread a 4x4 block of it, reading the two sets
// of 64 rows through shared memory in chunks of 16 columns. The full matrix is computed so
// every write is coalesced; (a-b)^2 == (b-a)^2 keeps it exactly symmetric with a 0 diagonal.
__global__ void calculateSimilarity(
        float* similarity,
        const float* dataset,
        const uint rows,
        const uint columns) {
    constexpr uint WORK = SIMILARITY_TILE / TILE;
    __shared__ float tileI[TILE][SIMILARITY_TILE + 1];   // [column][row], padded against bank conflicts
    __shared__ float tileJ[TILE][SIMILARITY_TILE + 1];
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;
    const uint thread = ty * TILE + tx;
    const uint rowStartI = blockIdx.y * SIMILARITY_TILE;
    const uint rowStartJ = blockIdx.x * SIMILARITY_TILE;
    float distance[WORK][WORK] = {};
    for (uint c = 0; c < columns; c += TILE) {
        for (uint load = thread; load < SIMILARITY_TILE * TILE; load += TILE * TILE) {
            const uint row = load / TILE;
            const uint column = c + load % TILE;
            const bool inColumns = column < columns;
            tileI[load % TILE][row] = (rowStartI + row < rows && inColumns) ? dataset[(rowStartI + row) * columns + column] : 0.0f;
            tileJ[load % TILE][row] = (rowStartJ + row < rows && inColumns) ? dataset[(rowStartJ + row) * columns + column] : 0.0f;
        }
        __syncthreads();
        for (uint k = 0; k < TILE; ++k) {
            float valueI[WORK], valueJ[WORK];
            for (uint w = 0; w < WORK; ++w) {
                valueI[w] = tileI[k][ty + w * TILE];
                valueJ[w] = tileJ[k][tx + w * TILE];
            }
            for (uint m = 0; m < WORK; ++m) {
                for (uint n = 0; n < WORK; ++n) {
                    const float difference = valueI[m] - valueJ[n];
                    distance[m][n] += difference * difference;
                }
            }
        }
        __syncthreads();
    }
    for (uint m = 0; m < WORK; ++m) {
        const uint i = rowStartI + ty + m * TILE;
        if (i >= rows) continue;
        for (uint n = 0; n < WORK; ++n) {
            const uint j = rowStartJ + tx + n * TILE;
            if (j < rows) similarity[i * rows + j] = -distance[m][n];
        }
    }
}


__global__ void setDiagonal(
        float* similarity,
        const float preference,
        const uint rows) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows) return;
    similarity[idx * rows + idx] = preference;
}


// Largest value in a row, its column, and the second largest value.
struct Top2 {
    float max;
    uint argmax;
    float second;
};


struct MergeTop2 {
    __device__ Top2 operator()(const Top2& a, const Top2& b) const {
        if (a.max >= b.max) return {a.max, a.argmax, fmaxf(a.second, b.max)};
        return {b.max, b.argmax, fmaxf(b.second, a.max)};
    }
};


// r(i,j) = s(i,j) - max_{k != j} (a(i,k) + s(i,k)).
// The max over k != j is the row max, except in the row max's own column, where it is
// the second largest value. One block per row finds both, so the update is O(N^2).
__global__ void updateResponsibility(
        float* responsibility,
        const float* availability,
        const float* similarity,
        const uint rows,
        const float damping) {
    const uint i = blockIdx.x;
    const float* availabilityRow = availability + i * rows;
    const float* similarityRow = similarity + i * rows;
    float* responsibilityRow = responsibility + i * rows;
    Top2 local = {-INFINITY, 0, -INFINITY};
    for (uint j = threadIdx.x; j < rows; j += blockDim.x) {
        local = MergeTop2()(local, {availabilityRow[j] + similarityRow[j], j, -INFINITY});
    }
    using BlockReduce = cub::BlockReduce<Top2, ROW_BLOCK_SIZE>;
    __shared__ typename BlockReduce::TempStorage tempStorage;
    __shared__ Top2 best;
    const Top2 reduced = BlockReduce(tempStorage).Reduce(local, MergeTop2());
    if (threadIdx.x == 0) best = reduced;
    __syncthreads();
    for (uint j = threadIdx.x; j < rows; j += blockDim.x) {
        const float maxOther = (j == best.argmax) ? best.second : best.max;
        const float value = similarityRow[j] - maxOther;
        responsibilityRow[j] = damping * responsibilityRow[j] + (1 - damping) * value;
    }
}


// columnSum[j] += sum of max(0, r(k,j)) over one chunk of rows k. columnSum must start at 0.
__global__ void sumPositiveColumns(
        float* columnSum,
        const float* responsibility,
        const uint rows) {
    const uint j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= rows) return;
    const uint kStart = blockIdx.y * COLUMN_CHUNK;
    const uint kEnd = min(kStart + COLUMN_CHUNK, rows);
    float sum = 0;
    for (uint k = kStart; k < kEnd; ++k) {
        sum += fmaxf(0.0f, responsibility[k * rows + j]);
    }
    atomicAdd(columnSum + j, sum);
}


// Per column j: r(j,j) and sum_{k != j} max(0, r(k,j)), stored contiguously
// so updateAvailability does not have to gather the diagonal.
__global__ void finalizeColumns(
        float* selfResponsibility,
        float* columnTotal,
        const float* columnSum,
        const float* responsibility,
        const uint rows) {
    const uint j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= rows) return;
    const float self = responsibility[j * rows + j];
    selfResponsibility[j] = self;
    columnTotal[j] = columnSum[j] - fmaxf(0.0f, self);
}


// a(i,j) = min(0, r(j,j) + sum_{k != i,j} max(0, r(k,j)))   for i != j
// a(j,j) = sum_{k != j} max(0, r(k,j))
// Both sums are the column total minus the excluded terms, so the update is O(N^2).
// One block per row.
__global__ void updateAvailability(
        float* availability,
        const float* responsibility,
        const float* selfResponsibility,
        const float* columnTotal,
        const uint rows,
        const float damping) {
    const uint i = blockIdx.x;
    float* availabilityRow = availability + i * rows;
    const float* responsibilityRow = responsibility + i * rows;
    for (uint j = threadIdx.x; j < rows; j += blockDim.x) {
        const float total = columnTotal[j];
        const float value = (i == j)
            ? total
            : fminf(0.0f, selfResponsibility[j] + total - fmaxf(0.0f, responsibilityRow[j]));
        availabilityRow[j] = damping * availabilityRow[j] + (1 - damping) * value;
    }
}


// Marks exemplars and sets *changed if any point's exemplar status differs from last time.
__global__ void findExemplars(
        uint* isExemplar,
        uint* changed,
        const float* availability,
        const float* responsibility,
        const uint rows) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows) return;
    const uint exemplar = (availability[idx * rows + idx] + responsibility[idx * rows + idx]) > 0;
    if (exemplar != isExemplar[idx]) *changed = 1;
    isExemplar[idx] = exemplar;
}


__global__ void extractExemplars(
        uint* exemplarIndices,
        const uint* isExemplar,
        const uint* prefixSum,
        const uint rows) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows || !isExemplar[idx]) return;
    exemplarIndices[prefixSum[idx]] = idx;
}


__global__ void assignClusters(
        uint* clusterAssignments,
        const uint* isExemplar,
        const uint* prefixSum,
        const uint* exemplarIndices,
        const float* responsibility,
        const float* availability,
        const uint exemplarCount,
        const uint rows) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows) return;
    if (isExemplar[idx]) {
        clusterAssignments[idx] = prefixSum[idx];
        return;
    }
    float bestScore = -INFINITY;
    uint bestExemplar = 0;
    const uint* exemplarIndicesEnd = exemplarIndices + exemplarCount;
    for (const uint* exemplar = exemplarIndices; exemplar != exemplarIndicesEnd; ++exemplar) {
        const uint exemplarValue = *exemplar;
        const float score = responsibility[idx * rows + exemplarValue] + availability[idx * rows + exemplarValue];
        if (score > bestScore) {
            bestScore = score;
            bestExemplar = exemplarValue;
        }
    }
    clusterAssignments[idx] = prefixSum[bestExemplar];
}


__forceinline__
void cudaCheck(const cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}


// Median of the off-diagonal similarities. The diagonal is 0 and sorts last,
// so the off-diagonal median sits at index N(N-1)/2.
float extractMedianSimilarity(const float* dSimilarity, float* dTempBuffer, const uint rows) {
    void* dTempStorage = nullptr;
    size_t tempStorageBytes = 0;
    cub::DeviceRadixSort::SortKeys(dTempStorage, tempStorageBytes, dSimilarity, dTempBuffer, rows * rows);
    cudaCheck(cudaMalloc(&dTempStorage, tempStorageBytes));
    cub::DeviceRadixSort::SortKeys(dTempStorage, tempStorageBytes, dSimilarity, dTempBuffer, rows * rows);
    cudaCheck(cudaFree(dTempStorage));
    const uint medianIndex = rows * (rows - 1) / 2;
    float medianSimilarity;
    cudaCheck(cudaMemcpy(&medianSimilarity, dTempBuffer + medianIndex, sizeof(float), cudaMemcpyDeviceToHost));
    return medianSimilarity;
}


uint affinityPropagation(
        uint* clusters,
        bool& converged,
        const float* dataset,
        const uint rows,
        const uint columns,
        const uint maxIterations,
        const uint convergenceIterations,
        const float damping) {
    const size_t matrixSize = size_t(rows) * rows * sizeof(float);
    float *dDataset;
    cudaCheck(cudaMalloc(&dDataset, rows * columns * sizeof(float)));
    cudaCheck(cudaMemcpy(dDataset, dataset, rows * columns * sizeof(float), cudaMemcpyHostToDevice));
    const uint gridSizeArray = (rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    float *dSimilarity, *dResponsibility, *dAvailability;
    float *dColumnSum, *dSelfResponsibility, *dColumnTotal;
    cudaCheck(cudaMalloc(&dSimilarity, matrixSize));
    cudaCheck(cudaMalloc(&dResponsibility, matrixSize));
    cudaCheck(cudaMalloc(&dAvailability, matrixSize));
    cudaCheck(cudaMalloc(&dColumnSum, rows * sizeof(float)));
    cudaCheck(cudaMalloc(&dSelfResponsibility, rows * sizeof(float)));
    cudaCheck(cudaMalloc(&dColumnTotal, rows * sizeof(float)));
    const dim3 similarityBlock(TILE, TILE);
    const dim3 similarityGrid((rows + SIMILARITY_TILE - 1) / SIMILARITY_TILE, (rows + SIMILARITY_TILE - 1) / SIMILARITY_TILE);
    calculateSimilarity<<<similarityGrid, similarityBlock>>>(dSimilarity, dDataset, rows, columns);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaFree(dDataset));
    const float medianSimilarity = extractMedianSimilarity(dSimilarity, dAvailability, rows);
    setDiagonal<<<gridSizeArray, BLOCK_SIZE>>>(dSimilarity, medianSimilarity, rows);
    cudaCheck(cudaMemset(dAvailability, 0, matrixSize));
    cudaCheck(cudaMemset(dResponsibility, 0, matrixSize));
    // rows + 1 entries: the scan over rows + 1 inputs puts the exemplar count in prefixSum[rows].
    uint *dIsExemplar, *dPrefixSum, *dChanged;
    cudaCheck(cudaMalloc(&dIsExemplar, (rows + 1) * sizeof(uint)));
    cudaCheck(cudaMalloc(&dPrefixSum, (rows + 1) * sizeof(uint)));
    cudaCheck(cudaMalloc(&dChanged, sizeof(uint)));
    cudaCheck(cudaMemset(dIsExemplar, 0, (rows + 1) * sizeof(uint)));
    void* dTempPrefixSum = nullptr;
    size_t tempPrefixSumBytes = 0;
    cub::DeviceScan::ExclusiveSum(dTempPrefixSum, tempPrefixSumBytes, dIsExemplar, dPrefixSum, rows + 1);
    cudaCheck(cudaMalloc(&dTempPrefixSum, tempPrefixSumBytes));
    const dim3 columnSumGrid((rows + ROW_BLOCK_SIZE - 1) / ROW_BLOCK_SIZE, (rows + COLUMN_CHUNK - 1) / COLUMN_CHUNK);
    uint exemplarCount = 0;
    uint unchangedIterations = 0;
    uint completedIterations = 0;
    converged = false;
    while (completedIterations < maxIterations) {
        updateResponsibility<<<rows, ROW_BLOCK_SIZE>>>(dResponsibility, dAvailability, dSimilarity, rows, damping);
        cudaCheck(cudaMemsetAsync(dColumnSum, 0, rows * sizeof(float)));
        sumPositiveColumns<<<columnSumGrid, ROW_BLOCK_SIZE>>>(dColumnSum, dResponsibility, rows);
        finalizeColumns<<<gridSizeArray, BLOCK_SIZE>>>(dSelfResponsibility, dColumnTotal, dColumnSum, dResponsibility, rows);
        updateAvailability<<<rows, ROW_BLOCK_SIZE>>>(
            dAvailability, dResponsibility, dSelfResponsibility, dColumnTotal, rows, damping
        );
        cudaCheck(cudaMemsetAsync(dChanged, 0, sizeof(uint)));
        findExemplars<<<gridSizeArray, BLOCK_SIZE>>>(dIsExemplar, dChanged, dAvailability, dResponsibility, rows);
        cub::DeviceScan::ExclusiveSum(dTempPrefixSum, tempPrefixSumBytes, dIsExemplar, dPrefixSum, rows + 1);
        cudaCheck(cudaGetLastError());
        ++completedIterations;
        uint changed;
        cudaCheck(cudaMemcpy(&changed, dChanged, sizeof(uint), cudaMemcpyDeviceToHost));
        cudaCheck(cudaMemcpy(&exemplarCount, dPrefixSum + rows, sizeof(uint), cudaMemcpyDeviceToHost));
        unchangedIterations = changed ? 0 : unchangedIterations + 1;
        if (unchangedIterations >= convergenceIterations && exemplarCount > 0) {
            converged = true;
            break;
        }
    }
    cudaCheck(cudaFree(dTempPrefixSum));
    cudaCheck(cudaFree(dChanged));
    cudaCheck(cudaFree(dColumnTotal));
    cudaCheck(cudaFree(dSelfResponsibility));
    cudaCheck(cudaFree(dColumnSum));
    cudaCheck(cudaFree(dSimilarity));
    if (exemplarCount == 0) {
        throw std::runtime_error("No exemplars found.");
    }
    uint *dExemplarIndices, *dClusterAssignments;
    cudaCheck(cudaMalloc(&dExemplarIndices, exemplarCount * sizeof(uint)));
    cudaCheck(cudaMalloc(&dClusterAssignments, rows * sizeof(uint)));
    extractExemplars<<<gridSizeArray, BLOCK_SIZE>>>(dExemplarIndices, dIsExemplar, dPrefixSum, rows);
    assignClusters<<<gridSizeArray, BLOCK_SIZE>>>(
        dClusterAssignments, dIsExemplar,
        dPrefixSum, dExemplarIndices,
        dResponsibility, dAvailability,
        exemplarCount, rows
    );
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaFree(dExemplarIndices));
    cudaCheck(cudaFree(dPrefixSum));
    cudaCheck(cudaFree(dIsExemplar));
    cudaCheck(cudaFree(dAvailability));
    cudaCheck(cudaFree(dResponsibility));
    cudaCheck(cudaMemcpy(clusters, dClusterAssignments, rows * sizeof(uint), cudaMemcpyDeviceToHost));
    cudaCheck(cudaFree(dClusterAssignments));
    cudaCheck(cudaDeviceSynchronize());
    return completedIterations;
}


std::tuple<
    std::vector<uint>,
    std::vector<float>,
    uint, uint>
loadCSV(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) {
        throw std::runtime_error("Failed to open file.");
    }
    std::string line;
    std::getline(file, line);
    std::stringstream ss(line);
    std::string cell;
    uint rows = 0;
    uint columns = 0;
    while (std::getline(ss, cell, ',')) ++columns;
    --columns;
    std::vector<uint> labels;
    std::vector<float> dataset;
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::vector<float> rowData;
        std::getline(ss, cell, ',');
        labels.push_back(std::stoi(cell));
        while (std::getline(ss, cell, ',')) {
            rowData.push_back(std::stof(cell));
        }
        dataset.insert(dataset.end(), rowData.begin(), rowData.end());
        ++rows;
    }
    return {labels, dataset, rows, columns};
}


int main() {
    try {
        auto [labels, dataset, rows, columns] = loadCSV("data/AffinityPropagation.csv");
        auto startTime = std::chrono::high_resolution_clock::now();
        uint* clusters = new uint[rows];
        bool converged;
        const uint iterations = affinityPropagation(clusters, converged, dataset.data(), rows, columns, 200, 15, 0.5f);
        const auto endTime = std::chrono::high_resolution_clock::now();
        const auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
        std::unordered_set<uint> uniqueClusters(clusters, clusters + rows);
        std::cout << "Number of clusters found: " << uniqueClusters.size();
        std::cout << " in " << iterations << " iterations";
        std::cout << (converged ? "\n" : " (did not converge)\n");
        std::cout << "Execution Time: " << duration.count() << " ms\n";
        delete[] clusters;
    }
    catch (const std::exception &ex) {
        std::cerr << "Error: " << ex.what() << "\n";
    }
    return 0;
}

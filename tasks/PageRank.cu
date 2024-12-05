#include <cub/cub.cuh>
#include <iostream>
#include <fstream>
#include <vector>
#include <thread>
#include <numeric>
#include <algorithm>
#include <chrono>
#include <charconv>

constexpr size_t BLOCK_SIZE = 512;



struct DataArrays {
    uint* ingoing = nullptr;
    uint* ingoingOffsets = nullptr;
    uint* outgoingOffsets = nullptr;
    uint edges = 0;
};


__global__ void clearBuffer(float* buffer, const float value, const uint size) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    buffer[idx] = value;
}


__global__ void calculateContribution(
        float* contribution,
        const float* dPageRank,
        const uint* outgoingOffsets,
        const uint nodes) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nodes) return;
    const uint outgoingCount = outgoingOffsets[idx + 1] - outgoingOffsets[idx];
    contribution[idx] = outgoingCount > 0 ? dPageRank[idx] / outgoingCount : 0.0f;
}


__global__ void calculatePageRank(
        float* pageRankOutput,
        float* rankDifference,
        const float* dPageRank,
        const float* contribution,
        const uint* ingoing,
        const uint* ingoingOffsets,
        const float tpFactor,
        const uint nodes) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nodes) return;
    const uint ingoingStart = ingoingOffsets[idx];
    const uint ingoingEnd = ingoingOffsets[idx + 1];
    float pageRank = 0;
    for (uint i = ingoingStart; i < ingoingEnd; ++i) {
        pageRank += contribution[ingoing[i]];
    }
    pageRank = (1 - tpFactor) / nodes + tpFactor * pageRank;
    pageRankOutput[idx] = pageRank;
    rankDifference[idx] = fabs(pageRank - dPageRank[idx]);
}


__forceinline__
void cudaCheck(const cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}


uint calculatePageRank(
        float* pageRank,
        const DataArrays& dataArrays,
        const uint nodes,
        const float tpFactor,
        const float tolerance,
        const uint maxIterations) {
    uint *dIngoing, *dIngoingOffsets, *dOutgoingOffsets;
    const size_t bufferSize = dataArrays.edges * sizeof(uint);
    const size_t offsetsSize = (nodes + 1) * sizeof(uint);
    cudaCheck(cudaMalloc(&dIngoing, bufferSize));
    cudaCheck(cudaMalloc(&dIngoingOffsets, offsetsSize));
    cudaCheck(cudaMalloc(&dOutgoingOffsets, offsetsSize));
    cudaCheck(cudaMemcpy(dIngoing, dataArrays.ingoing, bufferSize, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dIngoingOffsets, dataArrays.ingoingOffsets, offsetsSize, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dOutgoingOffsets, dataArrays.outgoingOffsets, offsetsSize, cudaMemcpyHostToDevice));
    float *dPageRank, *dPageRankOutput, *dContribution, *dRankDifference, *dRankDifferenceSum;
    const size_t pageRankSize = nodes * sizeof(float);
    cudaCheck(cudaMalloc(&dPageRank, pageRankSize));
    cudaCheck(cudaMalloc(&dPageRankOutput, pageRankSize));
    cudaCheck(cudaMalloc(&dContribution, pageRankSize));
    cudaCheck(cudaMalloc(&dRankDifference, pageRankSize));
    cudaCheck(cudaMalloc(&dRankDifferenceSum, sizeof(float)));
    const uint gridSize = (nodes + BLOCK_SIZE - 1) / BLOCK_SIZE;
    clearBuffer<<<gridSize, BLOCK_SIZE>>>(dPageRank, 1.0f / nodes, nodes);
    cudaCheck(cudaGetLastError());
    void *sumTempStorage = nullptr;
    size_t sumTempStorageBytes = 0;
    cub::DeviceReduce::Sum(nullptr, sumTempStorageBytes, dRankDifference, dRankDifferenceSum, nodes);
    cudaCheck(cudaMalloc(&sumTempStorage, sumTempStorageBytes));
    uint completedIterations = 0;
    for (; completedIterations < maxIterations; ++completedIterations) {
        calculateContribution<<<gridSize, BLOCK_SIZE>>>(
            dContribution, dPageRank, dOutgoingOffsets, nodes
        );
        calculatePageRank<<<gridSize, BLOCK_SIZE>>>(
            dPageRankOutput, dRankDifference, dPageRank, dContribution,
            dIngoing, dIngoingOffsets, tpFactor, nodes
        );
        cudaCheck(cudaGetLastError());
        std::swap(dPageRank, dPageRankOutput);
        cub::DeviceReduce::Sum(sumTempStorage, sumTempStorageBytes, dRankDifference, dRankDifferenceSum, nodes);
        float rankDifferenceSum;
        cudaCheck(cudaMemcpy(&rankDifferenceSum, dRankDifferenceSum, sizeof(float), cudaMemcpyDeviceToHost));
        if (rankDifferenceSum / nodes < tolerance) {
            ++completedIterations;
            break;
        }
    }
    cudaCheck(cudaFree(sumTempStorage));
    cudaCheck(cudaFree(dRankDifferenceSum));
    cudaCheck(cudaFree(dRankDifference));
    cudaCheck(cudaFree(dContribution));
    cudaCheck(cudaFree(dPageRankOutput));
    cudaCheck(cudaFree(dOutgoingOffsets));
    cudaCheck(cudaFree(dIngoingOffsets));
    cudaCheck(cudaFree(dIngoing));
    cudaCheck(cudaMemcpy(pageRank, dPageRank, pageRankSize, cudaMemcpyDeviceToHost));
    cudaCheck(cudaFree(dPageRank));
    cudaCheck(cudaDeviceSynchronize());
    return completedIterations;
}


// Skips whitespace and parses the next unsigned number; false at the end of input or on garbage.
bool parseUint(const char*& p, const char* end, uint& value) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    if (p == end) return false;
    const auto [next, error] = std::from_chars(p, end, value);
    if (error != std::errc()) return false;
    p = next;
    return true;
}


// Builds CSR arrays for the edges in [begin, end), which holds whole lines.
// On bad input it leaves data.ingoing as nullptr.
void processEdges(
        DataArrays& data,
        const char* begin,
        const char* end,
        const uint nodes) {
    data.ingoingOffsets = new uint[nodes + 1]();
    data.outgoingOffsets = new uint[nodes + 1]();
    uint from, to, edges = 0;
    for (const char* p = begin; parseUint(p, end, from); ++edges) {
        if (!parseUint(p, end, to) || from == 0 || to == 0 || from > nodes || to > nodes) return;
        data.ingoingOffsets[to - 1]++;
        data.outgoingOffsets[from - 1]++;
    }
    data.edges = edges;
    data.ingoingOffsets[nodes] = edges;
    data.outgoingOffsets[nodes] = edges;
    std::exclusive_scan(data.ingoingOffsets, data.ingoingOffsets + nodes, data.ingoingOffsets, 0);
    std::exclusive_scan(data.outgoingOffsets, data.outgoingOffsets + nodes, data.outgoingOffsets, 0);
    uint* ingoing = new uint[edges];
    uint* ingoingPositions = new uint[nodes]();
    for (const char* p = begin; parseUint(p, end, from);) {
        parseUint(p, end, to);
        --to;
        ingoing[data.ingoingOffsets[to] + ingoingPositions[to]++] = from - 1;
    }
    delete[] ingoingPositions;
    data.ingoing = ingoing;
}


void processArrays(
        DataArrays& dataArrays,
        const std::vector<DataArrays>& localArrayses,
        const uint nodeStart,
        const uint nodeEnd) {
    for (uint i = nodeStart; i < nodeEnd; ++i) {
        dataArrays.outgoingOffsets[i] = 0;
        dataArrays.ingoingOffsets[i] = 0;
        for (auto& localArrays : localArrayses) {
            dataArrays.ingoingOffsets[i] += localArrays.ingoingOffsets[i];
            dataArrays.outgoingOffsets[i] += localArrays.outgoingOffsets[i];
        }
        uint ingoingCurrent = dataArrays.ingoingOffsets[i];
        for (auto& localArrays : localArrayses) {
            const uint localIngoingEnd = localArrays.ingoingOffsets[i + 1];
            for (uint j = localArrays.ingoingOffsets[i]; j < localIngoingEnd; ++j) {
                dataArrays.ingoing[ingoingCurrent++] = localArrays.ingoing[j];
            }
        }
    }
}


std::pair<DataArrays, uint> parallelLoad(const std::string& filename) {
    uint numThreads = std::thread::hardware_concurrency();
    if (numThreads == 0) numThreads = 4;
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Failed to open file.");
    }
    std::vector<char> buffer(file.tellg());
    file.seekg(0);
    file.read(buffer.data(), buffer.size());
    file.close();
    const char* fileEnd = buffer.data() + buffer.size();
    const char* p = buffer.data();
    uint nodes, edges;
    if (!parseUint(p, fileEnd, nodes) || !parseUint(p, fileEnd, edges)) {
        throw std::runtime_error("Failed to read header.");
    }
    // Split the edge lines into one byte range per thread, each ending after a newline.
    std::vector<const char*> bounds(numThreads + 1);
    bounds[0] = std::find(p, fileEnd, '\n');
    if (bounds[0] != fileEnd) ++bounds[0];
    bounds[numThreads] = fileEnd;
    for (uint i = 1; i < numThreads; ++i) {
        const char* split = std::max(bounds[i - 1], bounds[0] + (fileEnd - bounds[0]) * i / numThreads);
        split = std::find(split, fileEnd, '\n');
        bounds[i] = split == fileEnd ? fileEnd : split + 1;
    }
    std::vector<DataArrays> dataArrayses(numThreads);
    std::vector<std::thread> threads;
    for (uint i = 0; i < numThreads; ++i) {
        threads.emplace_back(processEdges, std::ref(dataArrayses[i]), bounds[i], bounds[i + 1], nodes);
    }
    bool error = false;
    uint edgesRead = 0;
    for (uint i = 0; i < numThreads; ++i) {
        threads[i].join();
        if (dataArrayses[i].ingoing == nullptr) error = true;
        edgesRead += dataArrayses[i].edges;
    }
    auto freeLocal = [&dataArrayses]() {
        for (auto& array : dataArrayses) {
            delete[] array.ingoing;
            delete[] array.ingoingOffsets;
            delete[] array.outgoingOffsets;
        }
    };
    if (error || edgesRead != edges) {
        freeLocal();
        throw std::runtime_error("Failed to read data from file.");
    }
    DataArrays dataArrays;
    dataArrays.edges = edges;
    dataArrays.ingoing = new uint[edges];
    dataArrays.ingoingOffsets = new uint[nodes + 1];
    dataArrays.outgoingOffsets = new uint[nodes + 1];
    dataArrays.ingoingOffsets[nodes] = edges;
    dataArrays.outgoingOffsets[nodes] = edges;
    threads.clear();
    const uint nodesPerThread = nodes / numThreads;
    for (uint i = 0; i < numThreads; ++i) {
        const uint nodeStart = i * nodesPerThread;
        const uint nodeEnd = nodeStart + nodesPerThread + (i == numThreads - 1 ? nodes % numThreads : 0);
        threads.emplace_back(processArrays, std::ref(dataArrays), std::ref(dataArrayses), nodeStart, nodeEnd);
    }
    for (std::thread& thread : threads) thread.join();
    freeLocal();
    return {dataArrays, nodes};
}


int main() {
    try {
        auto startTime = std::chrono::high_resolution_clock::now();
        auto [graphData, nodes] = parallelLoad("data/PageRank.txt");
        std::vector<float> pageRank(nodes, 0.0f);
        uint iterations = calculatePageRank(pageRank.data(), graphData, nodes, 0.85f, 1e-10, 100);
        auto endTime = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
        std::cout << "PageRank Execution Time: " << duration.count() << " ms\n";
        std::cout << "Total Iterations: " << iterations << "\n";
        const uint top = std::min(10u, nodes);
        std::vector<uint> indices(nodes);
        std::iota(indices.begin(), indices.end(), 0);
        auto lambda = [&pageRank](uint a, uint b) {return pageRank[a] > pageRank[b];};
        std::partial_sort(indices.begin(), indices.begin() + top, indices.end(), lambda);
        std::cout << "Top " << top << " Nodes by PageRank:\n";
        for (uint i = 0; i < top; ++i) {
            // +1: node IDs in the input file start at 1
            std::cout << "Node " << indices[i] + 1 << " - PageRank: " << pageRank[indices[i]] << "\n";
        }
        delete[] graphData.ingoing;
        delete[] graphData.ingoingOffsets;
        delete[] graphData.outgoingOffsets;
    }
    catch (const std::exception &ex) {
        std::cerr << "Error: " << ex.what() << "\n";
    }
    return 0;
}

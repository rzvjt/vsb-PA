#include <iostream>
#include <fstream>
#include <array>
#include <vector>
#include <chrono>
#include <limits>
#include <mutex>
#include <thread>

constexpr size_t MAX_SIZE = 50;



std::tuple<
    std::array<size_t, MAX_SIZE>, 
    std::array<size_t, MAX_SIZE * MAX_SIZE>, 
    size_t>
loadData(const std::string &filename) {
    std::ifstream file(filename);
    if (!file) {
        throw std::runtime_error("Failed to open file.");
    }
    size_t problemSize;
    file >> problemSize;
    std::array<size_t, MAX_SIZE> lengths = {0};
    std::array<size_t, MAX_SIZE * MAX_SIZE> weights = {0};
    for (size_t i = 0; i < problemSize; ++i) {
        file >> lengths[i];
    }
    for (size_t i = 0; i < problemSize; ++i) {
        for (size_t j = 0; j < problemSize; ++j) {
            file >> weights[i * MAX_SIZE + j];
            if (j < i) {
                weights[i * MAX_SIZE + j] = weights[j * MAX_SIZE + i];
            }
        }
    }
    return {lengths, weights, problemSize};
}


size_t calculatePermutationCost(
        const std::array<size_t, MAX_SIZE> &lengths,
        const std::array<size_t, MAX_SIZE * MAX_SIZE>& weights,
        const std::array<size_t, MAX_SIZE>& permutation,
        const size_t permutationSize) {
    size_t cost = 0;
    for (size_t i = 0; i < permutationSize; ++i) {
        const size_t permI = permutation[i];
        for (size_t j = i + 1; j < permutationSize; ++j) {
            const size_t permJ = permutation[j];
            size_t sumLengths = 0;
            for (size_t k = i; k < j; ++k) {
                sumLengths += lengths[permutation[k]];
            }
            size_t dist = (lengths[permI] + lengths[permJ]) / 2 + sumLengths;
            cost += weights[permI * MAX_SIZE + permJ] * dist;
        }
    }
    return cost;
}


size_t calculatePermutationCostUniform(
        [[maybe_unused]] const std::array<size_t, MAX_SIZE> &lengths,
        const std::array<size_t, MAX_SIZE * MAX_SIZE>& weights,
        const std::array<size_t, MAX_SIZE>& permutation,
        const size_t permutationSize) {
    size_t cost = 0;
    for (size_t i = 0; i < permutationSize; ++i) {
        const size_t permI = permutation[i];
        for (size_t j = i + 1; j < permutationSize; ++j) {
            cost += weights[permI * MAX_SIZE + permutation[j]] * (j - i + 1);
        }
    }
    return cost;
}


struct GlobalRecData {
    size_t problemSize;
    std::array<size_t, MAX_SIZE> permutation = {0};
    size_t permutationCost = std::numeric_limits<size_t>::max();
    mutable std::mutex mutex;
    size_t (*calculateCost)(
        const std::array<size_t, MAX_SIZE>&,
        const std::array<size_t, MAX_SIZE * MAX_SIZE>&,
        const std::array<size_t, MAX_SIZE>&,
        size_t
    ) = nullptr;
};


struct ArrayLListNode {
    size_t value;
    ArrayLListNode* next;
};


struct RecInstanceData {
    std::array<size_t, MAX_SIZE> placed; 
    size_t placedSize;
    std::array<ArrayLListNode, MAX_SIZE> unplaced;
    ArrayLListNode* unplacedHead;
};


void branchAndBoundRec(
        GlobalRecData& globalData,
        RecInstanceData& instanceData,
        const std::array<size_t, MAX_SIZE * MAX_SIZE>& weights, 
        const std::array<size_t, MAX_SIZE>& lengths) {
    if (instanceData.unplacedHead == nullptr) {
        const size_t cost = globalData.calculateCost(lengths, weights, instanceData.placed, instanceData.placedSize);
        if (cost < globalData.permutationCost) {
            std::lock_guard<std::mutex> lock(globalData.mutex);
            if (cost < globalData.permutationCost) {
                globalData.permutationCost = cost;    
                std::copy(
                    instanceData.placed.begin(), 
                    instanceData.placed.begin() + instanceData.placedSize, 
                    globalData.permutation.begin()
                );
            }
        }
        return;
    }
    const size_t cost = globalData.calculateCost(lengths, weights, instanceData.placed, instanceData.placedSize);
    if (cost >= globalData.permutationCost) {
        return;
    }
    ArrayLListNode* previous = nullptr;
    ArrayLListNode* current = instanceData.unplacedHead;
    for (; current != nullptr; current = current->next) {
        // Mirror symmetry: a permutation and its reverse cost the same, so only
        // explore orders with facility 0 before facility 1. The unplaced list is
        // kept sorted, so 0 is unplaced exactly when it is the head.
        if (current->value == 1 && current != instanceData.unplacedHead) {
            previous = current;
            continue;
        }
        if (previous == nullptr) {
            instanceData.unplacedHead = current->next;
        }
        else {
            previous->next = current->next;
        }
        instanceData.placed[instanceData.placedSize++] = current->value;
        branchAndBoundRec(globalData, instanceData, weights, lengths);
        instanceData.placedSize -= 1;
        if (previous == nullptr) {
            instanceData.unplacedHead = current;
        }
        else {
            previous->next = current;
        }
        previous = current;
    }
}


std::pair<std::array<size_t, MAX_SIZE>, size_t> solveSrflpParallel(
        const std::array<size_t, MAX_SIZE>& lengths,
        const std::array<size_t, MAX_SIZE * MAX_SIZE>& weights,
        const size_t problemSize) {
    GlobalRecData globalData;
    globalData.problemSize = problemSize;
    globalData.calculateCost = calculatePermutationCostUniform;
    for (size_t i = 1; i < problemSize; ++i) {
        if (lengths[i] != lengths[0]) {
            globalData.calculateCost = calculatePermutationCost;
            break;
        }
    }
    std::array<RecInstanceData, MAX_SIZE> instanceData;
    std::vector<std::thread> threads;
    for (size_t threadIdx = 0; threadIdx < problemSize; ++threadIdx) {
        if (threadIdx == 1) {
            continue; // starting with 1 puts it before 0: covered by the mirror
        }
        instanceData[threadIdx].placed[0] = threadIdx;
        instanceData[threadIdx].placedSize = 1;
        for (size_t placeIdx = 0, i = 0; i < problemSize; ++i) {
            if (threadIdx == i) {
                continue;
            }
            instanceData[threadIdx].unplaced[placeIdx].next = &instanceData[threadIdx].unplaced[placeIdx + 1];
            instanceData[threadIdx].unplaced[placeIdx].value = i;
            placeIdx += 1;
        }
        instanceData[threadIdx].unplaced[problemSize - 2].next = nullptr;
        instanceData[threadIdx].unplacedHead = &instanceData[threadIdx].unplaced[0];
        threads.emplace_back(
            branchAndBoundRec,
            std::ref(globalData),
            std::ref(instanceData[threadIdx]), 
            std::ref(weights), 
            std::ref(lengths)
        );
    }
    for (auto& thread : threads) {
        thread.join();
    }
    return {globalData.permutation, globalData.permutationCost};
}



int main() {
    try {
        auto [lengths, weights, problemSize] = loadData("data/SRFLP.txt");
        auto startTime = std::chrono::high_resolution_clock::now();
        auto [permutation, permutationCost] = solveSrflpParallel(lengths, weights, problemSize);
        const auto endTime = std::chrono::high_resolution_clock::now();
        const auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
        std::cout << "Optimal Cost Found: " << permutationCost << "\n";
        std::cout << "Optimal Permutation: ";
        for (size_t i = 0; i < problemSize; ++i) {
            std::cout << permutation[i] << " ";
        }
        std::cout << "\nExecution Time: " << duration.count() << " ms\n";
    } 
    catch (const std::exception &ex) {
        std::cerr << "Error: " << ex.what() << "\n";
    }
    return 0;
}

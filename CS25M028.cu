#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/binary_search.h>
#include <thrust/copy.h>

#define INF 2147483647 // simply INT_MAX
#define BLOCK_SIZE 256 // you can change it.

#define STATE_NONE 0
#define STATE_NEAR 1
#define STATE_FAR  2

// ============================================================================
// CUDA KERNELS
// ============================================================================
__global__ void init_kernel(int *tent, int *queue_state, int *in_settled, int N, int source) 
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (v < N) 
    {
        tent[v] = (v == source) ? 0 : INF;
        queue_state[v] = STATE_NONE;
        in_settled[v] = 0;
    }
}

__global__ void relax_kernel(const int *list, int count, const int *offsets, const int *neighs, const int *weights, int *tent, int active_delta, bool light_phase, int cutoff, int *next, int *next_count, int *far, int *far_count, int *queue_state)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    int u = list[i];
    int du = tent[u];
    
    // Prevent overflow: INF + w would become negative
    if (du == INF) return;

    int start_edge = offsets[u];
    int end_edge = offsets[u + 1];

    for (int e = start_edge; e < end_edge; ++e)
    {
        int v = neighs[e];
        int w = weights[e];

        bool is_light = (w <= active_delta);
        if (is_light != light_phase) continue;

        int nd = du + w;

        // filter
        if (nd < tent[v])
        {
            int old = atomicMin(&tent[v], nd);
            
            // Only the threads that actually improved the distance proceed
            if (nd < old)
            {
                if (nd <= cutoff)
                {
                    // Belongs in the next Near queue
                    int old_state = atomicExch(&queue_state[v], STATE_NEAR);
                    if (old_state != STATE_NEAR)
                    {
                        int pos = atomicAdd(next_count, 1);
                        next[pos] = v;
                    }
                }
                else
                {
                    // Belongs in the Far queue
                    int old_state = atomicCAS(&queue_state[v], STATE_NONE, STATE_FAR);
                    if (old_state == STATE_NONE)
                    {
                        int pos = atomicAdd(far_count, 1);
                        far[pos] = v;
                    }
                }
            }
        }
    }
}

__global__ void prepare_near_kernel(const int *list, int count, int *queue_state, int *in_settled, int *settled, int *settled_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        int u = list[i];
        
        // Reset state so it can be re-queued if improved during this pass
        queue_state[u] = STATE_NONE;
        
        // Record in settled list uniquely for Phase 2
        if (atomicCAS(&in_settled[u], 0, 1) == 0)
        {
            int pos = atomicAdd(settled_count, 1);
            settled[pos] = u;
        }
    }
}

__global__ void gather_keys_kernel(const int *far, int count, const int *tent, int *keys)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        // Gather tentative distances for sorting
        keys[i] = tent[far[i]];
    }
}

// ============================================================================
// SINGLE SOURCE DELTA-STEPPING DRIVER
// ============================================================================
static inline int grid_for(int n) { 
    return (n + BLOCK_SIZE - 1) / BLOCK_SIZE; 
}

void run_delta_stepping_single_source(int source, int N, int delta_mode, int K,
    const int *d_offsets, const int *d_neighs, const int *d_weights, int *d_tent,
    int *&dNearQueue, int *&dNextQueue, int *&dFarQueue, int *&dFarTmp, int *dFarKeys,
    int *dQueueState, int *dSettled, int *dInSettled,
    int *dNextCount, int *dFarCount, int *dSettledCount,
    std::ofstream &outfile){
    // Launch initialization kernel
    init_kernel<<<grid_for(N), BLOCK_SIZE>>>(d_tent, dQueueState, dInSettled, N, source);

    // Put source into Far queue
    cudaMemcpy(dFarQueue, &source, sizeof(int), cudaMemcpyHostToDevice);
    int state_far = STATE_FAR;
    cudaMemcpy(dQueueState + source, &state_far, sizeof(int), cudaMemcpyHostToDevice);

    int far_count = 1;
    int near_count = 0;
    int cutoff = 0;
    int active_delta = 1;
    int last_cutoff = -1;
    bool first = true;

    while (true)
    {
        
        if (far_count == 0) break;

        gather_keys_kernel<<<grid_for(far_count), BLOCK_SIZE>>>(dFarQueue, far_count, d_tent, dFarKeys);
        
        thrust::device_ptr<int> dev_keys(dFarKeys);
        thrust::device_ptr<int> dev_vals(dFarQueue);

        thrust::sort_by_key(dev_keys, dev_keys + far_count, dev_vals);

        // pruning
        int g = (int)(thrust::upper_bound(dev_keys, dev_keys + far_count, last_cutoff) - dev_keys);
        if (g == far_count) break;

        // Dmin = smallest REAL key, never carried over from last round
        int Dmin;
        cudaMemcpy(&Dmin, dFarKeys + g, sizeof(int), cudaMemcpyDeviceToHost);

        int Dcutoff;
        if (delta_mode == -1) 
        {
            // Delta calculation and trace output
            int size = far_count - g;
            int i_target = std::min(K - 1, size - 1);
            
            cudaMemcpy(&Dcutoff, dFarKeys + g + i_target, sizeof(int), cudaMemcpyDeviceToHost);
            int raw = Dcutoff - Dmin;
            
            if (!first) 
            {
                outfile << raw << "\n";
            }
            active_delta = (raw == 0) ? 1 : raw;
        } 
        else 
        {
            long long c = (long long)Dmin + delta_mode;
            Dcutoff = (c > INF) ? INF : (int)c;
            active_delta = (delta_mode == 0) ? 1 : delta_mode;
        }

        // Right-inclusive extraction
        int end = (int)(thrust::upper_bound(dev_keys, dev_keys + far_count, Dcutoff) - dev_keys);
        near_count = end - g;
        
        thrust::device_ptr<int> dev_near(dNearQueue);
        thrust::device_ptr<int> dev_far_tmp(dFarTmp);

        thrust::copy(dev_vals + g, dev_vals + end, dev_near);
        thrust::copy(dev_vals + end, dev_vals + far_count, dev_far_tmp);

        std::swap(dFarQueue, dFarTmp);
        far_count = far_count - end;

        cutoff = Dcutoff;
        last_cutoff = Dcutoff;
        first = false;


        // Light edges
        cudaMemset(dSettledCount, 0, sizeof(int));
        cudaMemcpy(dFarCount, &far_count, sizeof(int), cudaMemcpyHostToDevice); 

        while (near_count > 0)
        {
            prepare_near_kernel<<<grid_for(near_count), BLOCK_SIZE>>>(
                dNearQueue, near_count, dQueueState, dInSettled, dSettled, dSettledCount
            );

            cudaMemset(dNextCount, 0, sizeof(int));

            relax_kernel<<<grid_for(near_count), BLOCK_SIZE>>>(
                dNearQueue, near_count, d_offsets, d_neighs, d_weights,
                d_tent, active_delta, true, cutoff,
                dNextQueue, dNextCount, dFarQueue, dFarCount, dQueueState
            );

            cudaMemcpy(&near_count, dNextCount, sizeof(int), cudaMemcpyDeviceToHost);
            std::swap(dNearQueue, dNextQueue);
        }

        // Heavy edges
        int settled_count = 0;
        cudaMemcpy(&settled_count, dSettledCount, sizeof(int), cudaMemcpyDeviceToHost);

        if (settled_count > 0)
        {
            relax_kernel<<<grid_for(settled_count), BLOCK_SIZE>>>(
                dSettled, settled_count, d_offsets, d_neighs, d_weights,
                d_tent, active_delta, false, cutoff,
                dNextQueue, dNextCount, dFarQueue, dFarCount, dQueueState
            );
        }

        cudaMemcpy(&far_count, dFarCount, sizeof(int), cudaMemcpyDeviceToHost);
    }
    
}

// ============================================================================
// MAIN FUNCTION
// ============================================================================

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>\n";
        return 1;
    }

    std::ifstream infile(argv[1]);
    if (!infile.is_open())
    {
        std::cerr << "Error: Unable to open input file " << argv[1] << "\n";
        return 1;
    }

    std::ofstream outfile(argv[2]);
    if (!outfile.is_open())
    {
        std::cerr << "Error: Unable to open output file " << argv[2] << "\n";
        return 1;
    }

    int delta_mode, K, N, E, S_count;
    infile >> delta_mode >> K;
    infile >> N >> E >> S_count;

    std::vector<int> sources(S_count);
    for (int i = 0; i < S_count; ++i)
    {
        infile >> sources[i];
    }

    int *offsets = new int[ N + 1 ] { 0 };
    for (int i = 0; i <= N; ++i)
    {
        infile >> offsets[i];
    }

    int *neighs = new int[ E ] { 0 };
    for (int i = 0; i < E; ++i)
    {
        infile >> neighs[i];
    }

    int *weights = new int[ E ] { 0 };
    for (int i = 0; i < E; ++i)
    {
        infile >> weights[i];
    }

    infile.close();

    int *d_offsets = nullptr, *d_neighs = nullptr, *d_weights = nullptr;
    cudaMalloc(&d_offsets, (N + 1) * sizeof(int));
    cudaMalloc(&d_neighs, E * sizeof(int));
    cudaMalloc(&d_weights, E * sizeof(int));

    cudaMemcpy(d_offsets, offsets, (N + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_neighs, neighs, E * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_weights, weights, E * sizeof(int), cudaMemcpyHostToDevice);

    int *d_tent = nullptr;
    cudaMalloc(&d_tent, N * sizeof(int));

    int *h_tent = new int[ N ] { 0 }; // sssp distance arry. tent means tentative distance
    


    int *dNearQueue = nullptr;
    int *dNextQueue = nullptr;
    int *dFarQueue = nullptr;
    int *dFarTmp = nullptr;
    int *dFarKeys = nullptr;
    int *dQueueState = nullptr;
    int *dSettled = nullptr;
    int *dInSettled = nullptr;


    int *dNextCount = nullptr;
    int *dFarCount = nullptr;
    int *dSettledCount = nullptr;

    cudaMalloc(&dNearQueue, N * sizeof(int));
    cudaMalloc(&dNextQueue, N * sizeof(int));
    cudaMalloc(&dFarQueue, N * sizeof(int));
    cudaMalloc(&dFarTmp, N * sizeof(int));
    cudaMalloc(&dFarKeys, N * sizeof(int));
    cudaMalloc(&dQueueState, N * sizeof(int));
    cudaMalloc(&dSettled, N * sizeof(int));
    cudaMalloc(&dInSettled, N * sizeof(int));

    
    cudaMalloc(&dNextCount, sizeof(int));
    cudaMalloc(&dFarCount, sizeof(int));
    cudaMalloc(&dSettledCount, sizeof(int));

    for (int i = 0; i < S_count; ++i)
    {
        int source = sources[i];

        outfile << source << "\n";

        run_delta_stepping_single_source(
           source, 
            N, 
            delta_mode, 
            K,
            d_offsets, 
            d_neighs, 
            d_weights, 
            d_tent,
            dNearQueue, 
            dNextQueue, 
            dFarQueue, 
            dFarTmp, 
            dFarKeys,
            dQueueState, 
            dSettled, 
            dInSettled,
            dNextCount, 
            dFarCount, 
            dSettledCount,
            outfile
        );

        cudaMemcpy(h_tent, d_tent, N * sizeof(int), cudaMemcpyDeviceToHost);

        for (int v = 0; v < N; ++v)
        {
            outfile << h_tent[v] << "\n";
        }
    }

    delete[] offsets;
    delete[] neighs;
    delete[] weights;

    cudaFree(d_offsets);
    cudaFree(d_neighs);
    cudaFree(d_weights);
    cudaFree(d_tent);
    
    cudaFree(dNearQueue);
    cudaFree(dNextQueue);
    cudaFree(dFarQueue);
    cudaFree(dFarTmp);
    cudaFree(dFarKeys);
    cudaFree(dQueueState);
    cudaFree(dSettled);
    cudaFree(dInSettled);
    cudaFree(dNextCount);
    cudaFree(dFarCount);
    cudaFree(dSettledCount);

    delete[] h_tent;

    outfile.close();
    return 0;
}
#include <mpi.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>

int main(int argc, char *argv[]){
    int comm_sz, my_rank;
    int n;
    if (argc < 2){
        return 1;
    }
    n = atoi(argv[1]);
    MPI_Init(&argc, &argv);
    
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    
    int local_n = n /comm_sz;
    int *local_a = malloc(sizeof(int) * local_n);
    int *local_b = malloc(sizeof(int) * local_n);
    int *local_z = malloc(sizeof(int) * local_n);
    
    int *A, *B;
    if (my_rank == 0){
        A = malloc(n * sizeof(int));
        B = malloc(n * sizeof(int));
        for (int i = 0; i < n; i++){
            A[i] = rand()%10;
            B[i] = rand()%10;
        }

        MPI_Scatter(A, local_n, MPI_INT, local_a, local_n, MPI_INT, 0, MPI_COMM_WORLD);
        free(A);
        MPI_Scatter(B, local_n, MPI_INT, local_b, local_n, MPI_INT, 0, MPI_COMM_WORLD);
        free(B);
    }else{
        MPI_Scatter(A, local_n, MPI_INT, local_a, local_n, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Scatter(B, local_n, MPI_INT, local_b, local_n, MPI_INT, 0, MPI_COMM_WORLD);
    }

    double start, finish;
    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();

    for (int local_i = 0; local_i < local_n; local_i++){
        local_z[local_i] = local_a[local_i] + local_b[local_i];
    }
    
    int *Z;
    if (my_rank == 0){
        Z = malloc(sizeof(int) * n);
        
        MPI_Gather(local_z, local_n, MPI_INT, Z, local_n, MPI_INT, 0, MPI_COMM_WORLD);
        free(Z);
    }else{
        MPI_Gather(local_z, local_n, MPI_INT, Z, local_n, MPI_INT, 0, MPI_COMM_WORLD);
    }
    free(local_z);


    finish = MPI_Wtime();

    double local_time = finish - start;

    double max_runtime;
    MPI_Reduce(&local_time, &max_runtime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (my_rank == 0){
        printf("esecuzione terminata in %f\n", max_runtime);
    }
    MPI_Finalize();
    return 0;
}


#include <mpi.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>


int main(int argc, char *argv[]){
    int comm_sz, my_rank;
    int n;
    double scalar;
    if (argc < 3){
        return 1;
    }
    n = atoi(argv[1]);
    scalar = atof(argv[2]);

    int comm_sz, my_rank;
    MPI_Init(&argc, &argv);
    
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    
    int local_n = n/comm_sz;
    int *A;
    int *local_a = malloc(sizeof(int)*local_n);
    int *local_z = malloc(sizeof(int) * local_n);

    if (my_rank == 0){
        A = malloc(n * sizeof(int));
        for (int i = 0; i < n; i++){
            A[i] = rand()%10;
        }
        for (int i = 0; i < n; i++){
            printf("%d ", A[i]);
        }

        MPI_Scatter(A, local_n, MPI_INT, local_a, local_n, MPI_INT, 0, MPI_COMM_WORLD);
        free(A);
    }else{
        MPI_Scatter(A, local_n, MPI_INT, local_a, local_n, MPI_INT, 0, MPI_COMM_WORLD);       
    }

    double start, finish;
    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();

    for (int local_i = 0; local_i < local_n; local_i++){
        local_z[local_i] = local_a[local_i] * scalar;
    }
    
    free(local_a);
    int *Z;
    if (my_rank == 0){
        Z = malloc(sizeof(int) * n);
        
        MPI_Gather(local_z, local_n, MPI_INT, Z, local_n, MPI_INT, 0, MPI_COMM_WORLD);
        free(Z);
    }else{
        MPI_Gather(local_z, local_n, MPI_INT, Z, local_n, MPI_INT, 0, MPI_COMM_WORLD);
    }

    free(local_z);
    
    MPI_Finalize();
    return 0;
}
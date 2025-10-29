#include <mpi.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>
#include <time.h>

//moltiplicazione matrice vettore parallelizzata per righe

double rand_num(){
    return 20 * (rand() / (double)RAND_MAX) -10;
}


void create_send_matrix(int n, int m, int local_m, double *local_A, int my_rank, int comm_sz){
    double *M = NULL;
    srand(time(NULL)*my_rank);
    if (my_rank == 0){
        M = malloc(n*m*sizeof(double));
        for (int i = 0; i < m; i++){
            for (int j = 0; j < n; j++){
                M[i * n + j] = rand_num();
                printf("%f ", M[i*n+j]);
            }
            printf("\n");
        }
        MPI_Scatter(M, n*local_m, MPI_DOUBLE, local_A, n*local_m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        free(M);
    }else{
        MPI_Scatter(M, n*local_m, MPI_DOUBLE, local_A, n*local_m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
}

void create_send_vector(int n, double *x, int my_rank){
    if (my_rank == 0){
        printf("VECTOR: \n");
        for (int i = 0; i < n; i++){
            x[i] = rand_num();
            printf("%f ", x[i]);
        }
        printf("\n");
    }
    MPI_Bcast(x, n,MPI_DOUBLE, 0, MPI_COMM_WORLD);

}

int main(int argc, char *argv[]){

    if (argc < 3){
        return 1;
    }

    int n = atoi(argv[1]);
    int m = atoi(argv[2]);

    int comm_sz, my_rank;
    MPI_Init(&argc, &argv);
    
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    
    int local_m = m/ comm_sz;
    double *local_A = malloc(sizeof(double)*n*local_m);
    double *local_v = malloc(sizeof(double) * n);
    double *local_result = calloc(local_m, sizeof(double));

    create_send_matrix(n,m,local_m, local_A, my_rank, comm_sz);
    create_send_vector(n, local_v, my_rank);

    double start, finish;
    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();

    for (int i = 0; i < local_m; i++){
        for (int j = 0; j < n; j++){
            local_result[i] += local_A[i * n + j] + local_v[j];
        }
    }
    free(local_A);
    free(local_v);

    int *result = NULL;
    if (my_rank == 0){
        result = malloc(m*sizeof(int));
        MPI_Gather(local_result,local_m, MPI_INT, result, local_m, MPI_INT, 0, MPI_COMM_WORLD);
        for (int i = 0; i <m; i++){
            
            printf("%d ", result[i]);
        }
        printf("\n");
        free(result);
    }else{
        MPI_Gather(local_result, local_m, MPI_INT, result, local_m, MPI_INT, 0, MPI_COMM_WORLD);
    }

    free(local_result);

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
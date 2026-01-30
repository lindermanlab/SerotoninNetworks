
### Logistic Classification a la Matrix Factorization

Mice $1, \ldots, M$, index with $m$
Drugs $1, \ldots, D$, index $d$

Mouse $m$ has drug $y_m \in \{1, \ldots, D\}$
Mouse $m$ has covariate $x_m \in \reals^K$

#### Encode data

We'll use one-hot encoding. Define $Y \in \reals^{M \times D}$ to be,
$$
Y_{md} = \begin{cases}
1 & y_m = d \\
0 & \textrm{otherwise}.
\end{cases}
$$

The data matrix $X \in \reals^{M \times K}$ is the matrix with rows $x_1, \ldots, x_M$.

#### Formulate logistic classification as a matrix factorization

Goal is to find $\theta \in \reals^{D \times K}$ that solves,
$$
\textrm{minimize}\quad L(X \theta^T, Y)
$$

#### Loss Function: Cross Entropy

Let $A = X \theta^T \in \reals^{M \times D}$. First we need the loss function
$$
L(A, Y) = -\sum_{m} \sum_d Y_{md} \log(\sigma_d(a_m))
$$

Our "residual" is
$$
	
$$

Next, we need the gradient
$$
\nabla_A L(A, Y) = -\sum_m \sum_d Y_{md} \frac{1}{\sigma_d(a_m)} \nabla \sigma_d(a_m) e_d^T
$$
$$
= -\sum_m e_m\sum_d Y_{md} (e_d - \sigma(a_m))^T
$$
where
$$
\nabla \sigma_d(a) = \sigma_d(a) ( e_d - \sigma(a))
$$

Since
$$
\sigma_d(p) = \frac{e^{p_d}}{\sum_{j} e^{p_j}} = e^{p_d} \cdot \frac{1}{\sum_{j} e^{p_j}}
$$

The derivative with respect to $k \neq d$ is,
$$
\partial_k \sigma_d(p) 
= -\frac{e^{p_d}}{\sum_{j} e^{p_j}} \frac{e^{p_k}}{\sum_{j} e^{p_j}}
= -\sigma_k(p) \sigma_d(p)
$$
The derivative with respect to $k = d$ is,
$$
\partial_d \sigma_d(p) = e^{p_d} \frac{1}{\sum_{j} e^{p_j}} - e^{p_d} \frac{1}{(\sum_{j} e^{p_j})^2} e^{p_d}
= \sigma_d(p) - \sigma_d(p)^2
$$
$$
= \sigma_d(p) (1 - \sigma_d(p))
$$

#### Loss Function: OVR
TODO

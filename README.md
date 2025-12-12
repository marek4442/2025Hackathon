# Search For Vortexes in a Rotating Bose-Einstein Condensate 🚀
This project was apart of WQCC x IBM Qiskit Fall Fest Hackathon in Fall 2025 and a continuation of such.
## Inspiration
I was interested in fluid dynamics and apriori read about Bose Einstein Condensates and seen demonstrations online as well and it sparked my interest, leading me to choose this as the subject of my project for the hackathon. 
## Assumptions
- Numerical Implementations based on [Kasamatsu et al., 2003](https://doi.org/10.1103/PhysRevA.67.033610).
- The BEC starts stationary but rotates
- Using a pancake shaped trapping potential 
- The solver computes over a 256x256 grid
- Vortex Detection based on [O'Riordan, L. J.]


## ✨ What it Achieves

- **Solves**:Time-Dependent Nonlinear Gross-Pitaeveski Equation
- **Transforms**: Turns the Nonlinear Gross-Pitaeveski equation into a triadiagonal subsystem and solves it as such.
- **Allows** A study of the GPE evolution over time.
- **Vortex Detection**: GPU and CPU versions for timely execution at a given the wavefunction at a certain step.
- **GPU Vortex Detection**: Abillity to run and process 100 steps on a 256x256 grid or 6.5 million data points in <10s on a NVIDIA T4 Tensor Core GPU.
- **Vortex Dynamics**- possible formation and annihilation of lattice structures and how they evolve over time.

- **Rough Numeric Stablization**: Ability to run >100 iterations allowing for seeing a more accurate representation of how the vortexes propogate over time. 
- **Google Colab**: Allows for exploration in the graphs and deeper analysis of vortex and the GPE itself.
##


## Further Work 🛠️
- **Complete Vortex Detection with a quantum computer**
- *Query 1*: How can we encode continuous data into discrete data with minimizing the information lost?
- *Query 2*: Can we maximize accuracy and minimize error? And is that done solely done by a quantum computer vortex detection algorithm or a hybrid approach? 
- **Removal Of Magic Numbers**
- *Creating a more robust solver:* Allow for multiple input formats,and user estimation on our initial wave function

- **Implementation of Different Trapping Potentials**
- **Implement Statisical Models**: Create a module in which shows plots, and useful statisitical summaries. 
- **Implement more Dynamics**: Based on Xin Lu's, Yongjun Yuan, and Yong Zhang paper for rotating spin-orbit coupled spin-1 "Bose Einstein Condensates" 


## Awards ##
- Community Favorite and Award Winner of WQCCxIBM Qiskit Fall Fest 2025
## References

- Kasamatsu, K., Tsubota, M., & Ueda, M. (2003). *Nonlinear dynamics of vortex lattice formation in a rotating Bose–Einstein condensate.* Physical Review A, 67, 033610. [DOI](https://doi.org/10.1103/PhysRevA.67.033610)
- Liu, X., Yuan, Y., & Zhang, Y. *An efficient compact splitting Fourier spectral method for computing the dynamics of rotating spin-orbit coupled spin-1 Bose–Einstein condensates.* Journal of Computational Physics. [Journal homepage](https://www.elsevier.com/locate/jcp)
- The TDMA solver function (`TDMAsolver`) in this project is adapted from a Python implementation by [cbellei](https://gist.github.com/cbellei/8ab3ab8551b8dfc8b081c518ccd9ada9) on GitHub Gist.
- O’Riordan, L. J. *Non-equilibrium vortex dynamics in rapidly rotating Bose–Einstein condensates.* Doctoral thesis, Okinawa Institute of Science and Technology Graduate University.


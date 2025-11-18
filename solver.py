import numpy as np
import math
import sympy as sp

from matplotlib.widgets import Slider
import matplotlib
matplotlib.use('TkAgg')  # or 'Qt5Agg' if you have PyQt5 installed
import matplotlib.pyplot as plt

class Solver:
    

    def __init__(self):
        self.time_step=1.0e-3
        #grid size
        self.j= np.arange(-128,127,1,dtype=int).tolist()
        self.k= np.arange(-128,127,1,dtype=int).tolist()
        #trap frequency for z in dimensionless
        self.omega_z=11.8*(2*math.pi)

    
        self.h=9.2
        #length
        self.a_h=0.728e-6
        
        self.a_hz=0

        
        self.C=500
        self.e_x=0.01
        self.e_y=-0.01
        self.space_mesh=0
        self.ground=None
        self.wave=None
        self.N=3.0e5
        self.omega=5*math.pi*2
        #external trap potential
        self.trap_p=[[0 for _ in range(256)] for _ in range(256)]
        self.waves={}
        self.norm=0
        self.vortexes={}


        

    def init_state(self):
        
        #Ψ ^ 0 _jk =( x_j+y_k^2)/2
        
        #start by initializing every state 
        self.space_mesh= 0.01
        self.wave=[]
        x=np.arange(-128,128,1)*self.space_mesh
        y=np.arange(-128,128,1)*self.space_mesh
        X,Y=np.meshgrid(x,y,indexing='ij')

        psi0=(1-self.omega)*(1/math.pi)*np.exp(-(X**2+Y**2)/2)+self.omega*(1/math.pi)*(X+(1j)*Y)*np.exp(-(X**2+Y**2)/2) 
        for j in range(256):
            for k in range(256):
                #self.e_x+=(25600)**-1
                #self.e_y-=(6400)**-1
                
                first=(1+self.e_x)*(((j-128)*self.space_mesh)**2)
                second=(1+self.e_y)*(((k-128)*self.space_mesh)**2)
                self.trap_p[j][k]=(first+second)/4

        self.norm=(np.sqrt(self.N))/self.a_h
        self.waves[0]=psi0*self.norm
        return psi0;

        

    def wave_func(self,n):
        self.init_state()
        for i in range(n):
            psi=self.waves[i]
            partial_wave=np.zeros((256,256),dtype=complex)
            full_wave=np.zeros((256,256),dtype=complex)
            vortex=np.zeros((256,256),dtype=float)
            for j in self.j:
                RHS=np.zeros(256,dtype=complex)
                alphas=np.zeros(256,dtype=complex)
                betas=np.zeros(256,dtype=complex)
                a= np.zeros(255,dtype=complex)
                b=np.zeros(255,dtype=complex)
                c= np.zeros(255,dtype=complex)
                j_id= j+128
                for k in self.k:
                    k_id= k+128
                   
                    delt_t= (self.time_step)/(2*(i+1))
                    #prev_id

                    #j-1,k
                    prev = psi[j_id-1,k_id] if j_id>0 else 0

                    #j,k
                    curr= psi[j_id,k_id]
                    
                
                    
                    nextE= psi[j_id+1,k_id] if j_id<255 else 0
                    secondDeriv = nextE - 2*curr+prev

                    firstDeriv = (nextE-prev)/2
                    
                    
                    derivParts = (1j)*self.omega*firstDeriv*j-secondDeriv/(self.time_step**2)
                    otherPart=curr*(self.trap_p[j_id][k_id]+self.C*np.abs(curr)**2)
                    if(np.abs(curr)**2==0):
                        vortex[j_id,k_id]=1
                    alpha = (delt_t/(self.time_step**2))+(1j)*delt_t*k*self.omega
                    beta = (1-2*alpha+(self.trap_p[j_id][k_id]+self.C*np.abs(curr**2)))
    
                    rhs=curr+delt_t*(derivParts+otherPart/2)
                    if k_id < 255:
                        a[k_id] = -alpha
                        c[k_id] = -alpha
                    
                    RHS[k_id]=rhs
                    betas[k_id]=(beta)
                #a = np.full(255, -alpha, dtype=complex)
                #b = np.full(256, beta, dtype=complex)
                #c = np.full(255, -alpha, dtype=complex)
                partial_wave[j_id,:]=self.TDMAsolver(a,betas,c,RHS)
            
            for k in self.k:
                RHS=np.zeros(256,dtype=complex)
                alphas=np.zeros(256,dtype=complex)
                betas=np.zeros(256,dtype=complex)
                a= np.zeros(255,dtype=complex)
                b=np.zeros(256,dtype=complex)
                c= np.zeros(255,dtype=complex)
                k_id= k+128
                for j in self.j:
                    j_id= j+128 
                    delt_t= (self.time_step)/(2*(i+1))
                    #prev_id
                        
                    prev = partial_wave[j_id-1,k_id] if j_id>0 else 0
                   
                    curr= partial_wave[j_id,k_id]
                    
    
                    nextE= partial_wave[j_id+1,k_id] if j_id<255 else 0
                    secondDeriv = nextE - 2*curr+prev
                    derivParts = (1j)*self.omega*firstDeriv*j-secondDeriv/(self.time_step**2)
                    alpha = (delt_t/(self.time_step**2))-(1j)*delt_t*k*self.omega
                    
                    beta = (1-2*alpha+(self.trap_p[j_id][k_id]+self.C*np.abs(curr)**2))
                    rhs=curr+delt_t*(derivParts+otherPart/2)
                    
                    RHS[j_id]=rhs
                    betas[j_id]=(beta)
                    if j_id < 255:
                        a[j_id] = -alpha
                        c[j_id] = -alpha
                full_wave[:,k_id] =self.TDMAsolver(a,betas,c,RHS)

            self.vortexes[i]=vortex
            self.waves[i+1]=full_wave/(np.linalg.norm(full_wave)*self.space_mesh)

                
            
            
                    
            

   

    def create_tridiagonal(self,n,a,b,c):
        matrix=np.zeros((n,n))
        np.fill_diagonal(matrix,b)
        np.fill_diagonal(matrix[:-1, 1:], a)
        np.fill_diagonal(matrix[1:,:-1],c)
        return matrix
  
        
    def ground_state(self):
      
        z= sp.symbols('z')
        self.a_hz=self.a_h/sp.sqrt(self.h)
        first = sp.sqrt(1/(sp.sqrt(2*math.pi)*self.a_hz))
        second = sp.exp(((-z**2)/(4*(self.a_hz**2))))
        return first*second
    def print_out(self):
        print("hi")
    def TDMAsolver(self,a, b, c, d):
 
        nf = len(d) # number of equations
        ac, bc, cc, dc = (x.copy() for x in (a, b, c, d)) # copy arrays & cast to floats
        for it in range(1, nf):
            mc = ac[it-1]/bc[it-1]
            bc[it] = bc[it] - mc*cc[it-1]
            dc[it] = dc[it] - mc*dc[it-1]
     
        xc = np.zeros(nf,dtype=complex)
        xc[-1] = dc[-1]/bc[-1]
     
        for il in range(nf-2, -1, -1):
            xc[il] = (dc[il]-cc[il]*xc[il+1])/bc[il]
     
        return xc
    
def slider(wave_d):
    keys=list(wave_d.keys())

    fig, ax=plt.subplots(figsize=(10,8))
    plt.subplots_adjust(bottom=0.2)
    im=ax.imshow(np.angle(wave_d[keys[0]]),cmap='hsv',vmin=-np.pi,vmax=np.pi)
    ax.set_title(f'Frame: {keys[0]}')
    plt.colorbar(im,ax=ax)
    slider= Slider(plt.axes([0.2, 0.05, 0.6, 0.03]), 'Frame', 
                    0, len(keys)-1, valinit=0, valstep=1)
    
    def update(v):
        idx=int(v)
        im.set_data(np.angle(wave_d[keys[idx]]))
        ax.set_title(f'Frame: {keys[idx]}')
        fig.canvas.draw_idle()
    

    slider.on_changed(update)
    plt.show()

def main():
    ma=Solver()
    ma.wave_func(20)
    slider(ma.waves)


if __name__=="__main__":
    main()


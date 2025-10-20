import torch as t
import copy
import numpy as np


from .quantizer import Quantizer
from torch.autograd.function import InplaceFunction
from torch.autograd.variable import Variable
#from ...main import *
import sys
#sys.path.append('/home/gild/Lsq_with_gSTE')
#import .main


def grad_scale(x, scale):
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad


def round_pass(x):
    y = x.round()
    y_grad = x
    return (y - y_grad).detach() + y_grad

# Straight-through sign: forward = sign(x), backward = identity
def sign_pass(x: t.Tensor) -> t.Tensor:
    y = x.sign()
    y_grad = x
    return (y - y_grad).detach() + y_grad

thd_learn_list=[]
thd_list=[]
x=np.array([0])
def update_lists(thd_learn,thd,layerIdx):
    if layerIdx == 5:
        global x
        x=np.append(x,copy.deepcopy(thd_learn).data.cpu())
        thd_learn_list.append(copy.deepcopy(thd_learn).data.cpu())
        thd_list.append(copy.deepcopy(thd))

count_inst=0


class split_grad(InplaceFunction):

    @staticmethod
    def forward(ctx, x , x_prev,v_hat):

        return x

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output == None:
            print (" None here")
        return grad_output ,grad_output,grad_output

class Save_prev_params(InplaceFunction):

    @staticmethod
    def forward(ctx, x , a,name,xdivs,Qp,Qn):
        ctx.save_for_backward(a,xdivs)
        ctx.name=name
        ctx.Qp=Qp
        ctx.Qn=Qn
        ctx.sizex=x.shape
        ctx.sizea=a.shape
        #print("cehck the name ub save pre pramara ",name)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output == None:
            print (" None here")
        a,xdivs=ctx.saved_tensors
        # Safe, sign-preserving inverse to avoid division-by-zero when xdivs == 0
        eps = 1e-8
        sdivx = xdivs.sign() / (xdivs.abs().clamp_min(eps))
        save_gradients.update_grad(ctx.name, grad_output)

        #a_tensor=t.full(sdivx.size(),a.item()).cuda()
        a_tensor = a

        checkge0 = xdivs.ge(0)

        mult_calc = t.where(checkge0*a_tensor.le(ctx.Qp*sdivx-0.5), 1, 0)
        mult_calc = t.where(checkge0*a_tensor.le(ctx.Qp*sdivx)*a_tensor.ge(ctx.Qp*sdivx-0.5), (1 + a), mult_calc)
        mult_calc = t.where(checkge0*a_tensor.le(ctx.Qp*sdivx+0.5)*a_tensor.ge(ctx.Qp*sdivx), a, mult_calc)

        checkle0 = xdivs.le(0)
        mult_calc = t.where(checkle0 * a_tensor.le(ctx.Qn * sdivx - 0.5), 1, mult_calc)
        mult_calc = t.where(checkle0 * a_tensor.le(ctx.Qn * sdivx) * a_tensor.ge(ctx.Qn * sdivx - 0.5), (1 + a), mult_calc)
        mult_calc = t.where(checkle0 * a_tensor.le(ctx.Qn * sdivx + 0.5) * a_tensor.ge(ctx.Qn * sdivx), a, mult_calc)

        save_gradients.update_mult(ctx.name, mult_calc)

        # return zeros on the correct device/dtype
        return xdivs.new_zeros(ctx.sizex), a.new_zeros(ctx.sizea), None, None, None, None


class Save_prev_paramsPassthrough(InplaceFunction):
    """
    Same as Save_prev_params but does NOT cut the gradient to the first input.
    We still record grad and the piecewise multiplier for analytical 'a' updates.
    """
    @staticmethod
    def forward(ctx, x , a, name, xdivs, Qp, Qn):
        ctx.save_for_backward(a, xdivs)
        ctx.name = name
        ctx.Qp = Qp
        ctx.Qn = Qn
        ctx.sizex = x.shape
        ctx.sizea = a.shape
        return x

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None, None, None, None
        a, xdivs = ctx.saved_tensors
        # safe, sign-preserving inverse to avoid div-by-zero
        eps = 1e-8
        sdivx = xdivs.sign() / (xdivs.abs().clamp_min(eps))

        save_gradients.update_grad(ctx.name, grad_output)

        a_tensor = a
        checkge0 = xdivs.ge(0)
        mult_calc = t.where(checkge0 * a_tensor.le(ctx.Qp * sdivx - 0.5), 1, 0)
        mult_calc = t.where(checkge0 * a_tensor.le(ctx.Qp * sdivx) * a_tensor.ge(ctx.Qp * sdivx - 0.5), (1 + a), mult_calc)
        mult_calc = t.where(checkge0 * a_tensor.le(ctx.Qp * sdivx + 0.5) * a_tensor.ge(ctx.Qp * sdivx), a, mult_calc)

        checkle0 = xdivs.le(0)
        mult_calc = t.where(checkle0 * a_tensor.le(ctx.Qn * sdivx - 0.5), 1, mult_calc)
        mult_calc = t.where(checkle0 * a_tensor.le(ctx.Qn * sdivx) * a_tensor.ge(ctx.Qn * sdivx - 0.5), (1 + a), mult_calc)
        mult_calc = t.where(checkle0 * a_tensor.le(ctx.Qn * sdivx + 0.5) * a_tensor.ge(ctx.Qn * sdivx), a, mult_calc)

        save_gradients.update_mult(ctx.name, mult_calc)

        # pass gradient through to x; keep zeros for 'a'
        return grad_output, a.new_zeros(ctx.sizea), None, None, None, None


class grad_a(InplaceFunction):

    @staticmethod
    def forward(ctx, a,name,x,a_grad):
        ctx.sizex=x.shape
        ctx.save_for_backward(a_grad)
        ctx.name=name
        return x.detach()*a

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output == None:
            print (" None here")
        a_grad, = ctx.saved_tensors
        #a_grad = save_gradients.get_grad(ctx.name).cuda()*save_gradients.get_mult(ctx.name).cuda()

        #where_flip = t.where(t.sign(grad_output).ne(t.sign(save_gradients.get_grad_for_flip(ctx.name))), 1, 0)
        #new_flip_count = t.where(where_flip.eq(1), save_gradients.get_flip_count(ctx.name) + 1, 0)
        #save_gradients.update_flip_count(ctx.name,new_flip_count)

        #save_gradients.update_grad_for_flip(ctx.name,grad_output * a)
        #print("grad_output.detach()*a_grad.detach() ",grad_output.detach()*a_grad.detach())
        #print("here 2 ")
        # return device-aware tensors
        return a_grad.new_ones(a_grad.shape), None, grad_output.new_zeros(ctx.sizex), None


class Calc_grad_a_STE(InplaceFunction):

    @staticmethod
    def forward(ctx, x , a,name):
        ctx.save_for_backward(a)
        ctx.name=name
        #ctx.name=name
        return x

    @staticmethod
    def backward(ctx, grad_output):
        #if grad_output == None:
        #    print (" None here")
        a, = ctx.saved_tensors
        #print("cehck nameeee : ",ctx.name)
        #a_grad = save_gradients.get_grad(ctx.name).cuda()*save_gradients.get_mult(ctx.name).cuda()
        #grad_out=grad_a.apply(a,ctx.name,grad_output.detach(),a_grad.detach())
        #print("here 1 ")
        #grad_out=grad_output
        #if grad_output.sum() == 0 or grad_output == None:
        #    print("grad name is : ",ctx.name," grad is : ",grad_output)
        return a*grad_output.detach(), None, None
    
class Calc_grad_a_STE_Meta(InplaceFunction):

    @staticmethod
    def forward(ctx, x , a,b,name):
        ctx.save_for_backward(a,b)
        ctx.name=name
        #ctx.name=name
        return x

    @staticmethod
    def backward(ctx, grad_output):
        #if grad_output == None:
        #    print (" None here")
        a,b = ctx.saved_tensors
        #print("cehck nameeee : ",ctx.name)
        #a_grad = save_gradients.get_grad(ctx.name).cuda()*save_gradients.get_mult(ctx.name).cuda()
        #grad_out=grad_a.apply(a,ctx.name,grad_output.detach(),a_grad.detach())
        #print("here 1 ")
        #grad_out=grad_output
        #if grad_output.sum() == 0 or grad_output == None:
        #    print("grad name is : ",ctx.name," grad is : ",grad_output)
        #if a ==None or b==None:
        #    print("ererereroreroere")
        #if grad_output == None:
        #    print("issue here now")
        #else:
        #    print("check here now")
        #print("b is : ",b.sum())
        return a*grad_output.detach(), a.new_zeros(a.shape), b.new_zeros(b.shape), None

class Clamp_STE(InplaceFunction):

    @staticmethod
    def forward(ctx, i,x_parallel, min_val, max_val,a):
        #ctx._mask1 = (i.ge(min_val/a) * i.le(max_val/a))
        ctx.shapea=a.shape
        maxdiva = max_val / a
        mindiva = min_val / a
        ctx._mask1 = i.ge(mindiva) * i.le(maxdiva)
        ctx._mask2 = (x_parallel.ge(min_val) * x_parallel.le(max_val))
        return i.clamp(min_val, max_val)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output == None:
            print (" None here")
        mask1 = Variable(ctx._mask1.type_as(grad_output.data))

        mask2 = Variable(ctx._mask2.type_as(grad_output.data))
        return grad_output * mask1, grad_output * mask2, None, None, grad_output.new_zeros(ctx.shapea)


class save_gradients():
    prev_grad={}
    prev_mult={}
    prev_grad_for_flip={}
    flip_count={}
    prev_vdivs={}
    @staticmethod
    def get_mult(name):
        return save_gradients.prev_mult[name]

    @staticmethod
    def update_mult(name, mult):
        #print(" check update mule : ",name)
        save_gradients.prev_mult.update({name: mult})

    @staticmethod
    def get_vdivs(name):
        #print("name in get_vdivs : ",name)

        return save_gradients.prev_vdivs[name]

    @staticmethod
    def update_vdivs(name, vdivs):
        #print("name in update_vdivs : ",name)

        save_gradients.prev_vdivs.update({name: vdivs.detach()})

    @staticmethod
    def get_grad(name):
        #print("name in get_grad : ",name)
        return save_gradients.prev_grad[name]

    @staticmethod
    def update_grad(name,grad):
        #print("name in update_grad : ",name)
        save_gradients.prev_grad.update({name: grad})

    @staticmethod
    def get_grad_for_flip(name):
        return save_gradients.prev_grad_for_flip[name]

    @staticmethod
    def update_grad_for_flip(name, grad):
        save_gradients.prev_grad_for_flip.update({name: grad})

    @staticmethod
    def get_flip_count(name):
        return save_gradients.flip_count[name]

    @staticmethod
    def update_flip_count(name, grad):
        save_gradients.flip_count.update({name: grad})

class LsqQuan(Quantizer):
    def __init__(self, bit, all_positive=False, symmetric=False, per_channel=True):
        super().__init__(bit)
        global count_inst
        self.name = count_inst
        #print("aft self.name :",self.name )
        count_inst += 1
        save_gradients.update_grad(self.name,t.nn.Parameter(t.zeros(1)))
        save_gradients.update_mult(self.name, t.nn.Parameter(t.zeros(1)))
        self.is_weight=False
        self.mean_of_input=0
        self.get_v_hat_grads = False
        self.bit=bit
        if all_positive:
            assert not symmetric, "Positive quantization cannot be symmetric"
            # unsigned activation is quantized to [0, 2^b-1]
            self.thd_neg = 0
            self.thd_pos = 2 ** bit - 1
        else:
            #self.is_weight =True
            if symmetric:
                # signed weight/activation is quantized to [-2^(b-1)+1, 2^(b-1)-1]
                self.thd_neg = - 2 ** (bit - 1) + 1
                self.thd_pos = 2 ** (bit - 1) - 1
            else:
                # signed weight/activation is quantized to [-2^(b-1), 2^(b-1)-1]
                self.thd_neg = - 2 ** (bit - 1)
                self.thd_pos = 2 ** (bit - 1) - 1

        self.per_channel = per_channel
        self.s = t.nn.Parameter(t.ones(1))
        self.a = t.nn.Parameter(t.ones(1))
        self.b = t.nn.Parameter(t.zeros(1))#used for meta network linear layer
        self.v_hat = t.nn.Parameter(t.ones(1))
        self.learn_Qn = True
        self.prev_x=t.zeros(1,device ="cuda")
        self.direction=t.zeros(1,device ="cuda")
        self.osc_counter=t.zeros(1,device ="cuda")
        self.using_gdtuo=False
        self.num_solution=0
        self.T=0
        self.counter=0
        self._fp32_cached_weight = None
        self._fp32_init_done = False
        self.fp32_quant_init_mode = None
        self.prefers_single_phase = False
        self.x_from_quant = None
    def update_strname(self,strname):
        self.strname=strname
    
    def update_num_solution(self,num_solution,T):
        self.num_solution=num_solution
        self.T=T

    def init_from(self, x, *args, **kwargs):
        print("here now")
        if self.per_channel:
            self.s = t.nn.Parameter(
                x.detach().abs().mean(dim=list(range(1, x.dim())), keepdim=True) * 2 / (self.thd_pos ** 0.5))
            #print("check dim : ",x.size()," check size : ",x.size())
            self.is_weight=True
            self.a=t.nn.Parameter(t.ones(x.size()))
            self.v_hat = t.nn.Parameter(t.ones(x.size()))
            print("dmadamda mad madda madam 4444444")
            if self.num_solution == 2:
                my_list = [i for i in x.size()]
                my_list=[self.T]+my_list
                my_tupel=tuple(my_list)
                self.a=t.nn.Parameter(t.ones(my_tupel))
            if self.num_solution == 1.5:
                self.b = t.nn.Parameter(t.zeros(x.size()))
        else:
            self.s = t.nn.Parameter(x.detach().abs().mean() * 2 / (self.thd_pos ** 0.5))
            self.a = t.nn.Parameter(t.ones(1))
            self.v_hat = t.nn.Parameter(t.ones(1))

    def check_oscillations(self,x):
        if not self.prev_x.shape==t.zeros(1,device ="cuda").shape:
            #print((x/self.s).round())
            new_direction=t.where(self.prev_x.round().lt((x/self.s).round()), 1, self.direction)
            new_direction = t.where(self.prev_x.round().gt((x/self.s).round()), 2, new_direction)
            osc_counter_new = t.where(new_direction.ne(self.direction), self.osc_counter + 1,self.osc_counter)
            #if self.name ==1 and not osc_counter_new.sum() == self.osc_counter.sum():
                #print("sizes : ", self.new_direction.size(), self.direction.size(), self.osc_counter.size())
                #print("osc counter = ",self.osc_counter)
                #print(" sumes : ",osc_counter_new.sum(),self.osc_counter.sum())


            self.osc_counter=osc_counter_new
            #if t.where(a)
            self.direction=new_direction
        #print(self.prev_x)
        #if self.name==3:
        #    print(" Num osc : ",self.osc_counter.sum())
        self.prev_x=(x/self.s).detach()


    def forward_original(self, x):#original forward from lsq
        if self.per_channel:
            if self.thd_pos !=0:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            else:
                s_grad_scale=1.0
        else:
            if self.thd_pos !=0:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            else:
                s_grad_scale=1.0
        s_scale = grad_scale(self.s, s_grad_scale)
        
        x = x / s_scale
        x = t.clamp(x, self.thd_neg, self.thd_pos)
        x = round_pass(x)
        x = x * s_scale
        return x
    
    def forward_original_init_quan(self, x):#original forward from lsq
        if self.per_channel:
            if self.thd_pos !=0:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            else:
                s_grad_scale=1.0
        else:
            if self.thd_pos !=0:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            else:
                s_grad_scale=1.0
        s_scale = grad_scale(self.s, s_grad_scale)
        if self.x_from_quant ==None and self.is_weight:
            self.x_from_quant = copy.deepcopy(x)
            self.x_from_quant = self.x_from_quant / s_scale
            self.x_from_quant = t.clamp(self.x_from_quant, self.thd_neg, self.thd_pos)
            self.x_from_quant = round_pass(x)
            self.x_from_quant = self.x_from_quant * s_scale
        
        return self.x_from_quant

    def forward_no_quantization(self, x):#no quantization
        return x

    def reset_fp32_quant_init(self):
        """Reset the cached FP32 weights so quantized init can run again."""
        self._fp32_cached_weight = None
        self._fp32_init_done = False
        self.fp32_quant_init_mode = None
        self.prefers_single_phase = False

    def forward_quantized_init_fp32(self, x):
        """Quantize once using LSQ-style rounding, then train weights in FP32."""
        if not self.is_weight:
            return x

        self.prefers_single_phase = True

        cache_miss = (
            not self._fp32_init_done
            or self._fp32_cached_weight is None
            or self._fp32_cached_weight.shape != x.shape
        )

        if cache_miss:
            self.fp32_quant_init_mode = 'lsq'
            with t.no_grad():
                eps = t.finfo(x.dtype).tiny
                s_scale = self.s.detach().to(x.dtype)
                s_scale = s_scale.clamp_min(eps)
                x_scaled = x.detach() / s_scale
                x_clamped = x_scaled.clamp(self.thd_neg, self.thd_pos)
                x_rounded = x_clamped.round()
                self._fp32_cached_weight = (x_rounded * s_scale).clone()
            self._fp32_init_done = True
        else:
            self._fp32_cached_weight = x.detach().clone()

        return x + (self._fp32_cached_weight - x.detach())

    def forward_dorefa_quantized_init_fp32(self, x):
        """Quantize once with DoReFa binary, then continue FP32 training."""
        if not self.is_weight:
            return x

        self.prefers_single_phase = True

        cache_miss = (
            not self._fp32_init_done
            or self._fp32_cached_weight is None
            or self._fp32_cached_weight.shape != x.shape
        )

        if cache_miss:
            self.fp32_quant_init_mode = 'dorefa_binary'
            with t.no_grad():
                x_detached = x.detach()
                mean_abs = x_detached.abs().mean().clamp_min(1e-8)
                x_q = t.sign(x_detached) * mean_abs
                self._fp32_cached_weight = x_q.clone()
            self._fp32_init_done = True
        else:
            self._fp32_cached_weight = x.detach().clone()

        return x + (self._fp32_cached_weight - x.detach())


    
    def forward_analytical_gSTE(self, x):#with learn a gdtuo generalized optimizer
        #learn STE
        self.mean_of_input=x.mean()
        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        s_scale = grad_scale(self.s, s_grad_scale)

        if self.is_weight:
            #self.check_oscillations(x)
            #print("check str name",self.strname)
            
            
            if self.get_v_hat_grads==False:
                #print("In bad")

                x_parallel = x.detach()
                x_parallel = x_parallel / s_scale
                xdivs_save=x_parallel.detach()
                x_prev=x.detach()
                x = Calc_grad_a_STE.apply(x,self.a,self.name)
                x_prev = Save_prev_params.apply(x, self.a, self.strname, xdivs_save, self.thd_pos, self.thd_neg)#changed the position to be after calc_grad
                x = x / s_scale.detach()
                x = Clamp_STE.apply(x,x_parallel, self.thd_neg, self.thd_pos,self.a)
                x = round_pass(x)
                x = x * s_scale
                
            else:
                with t.no_grad():
                    x_prev=x.detach()
                    s_scale = grad_scale(self.s, s_grad_scale)
                    x = x / s_scale
                    vdivs = x.detach()
                    vdivs_Qq = t.where(vdivs>0 , vdivs*self.thd_pos , vdivs*self.thd_neg)
                    save_gradients.update_vdivs(self.strname,vdivs_Qq)
                    x = t.clamp(x, self.thd_neg, self.thd_pos)
                    x = round_pass(x)
                    x = x * s_scale
            x = split_grad.apply(x,x_prev,self.v_hat)        

        else:
            #print(" check if here : ",self.strname)
            #print("str name in elses : ",self.strname)
            x = x / s_scale

            x = t.clamp(x, self.thd_neg, self.thd_pos)
            x = round_pass(x)
            x = x * s_scale

        return x
    
    def forward_dorefa_analytical_before_fix(self, x):
        """
        DoReFa‐style weight quant + analytical gSTE two‐phase forward.
        Activations remain full precision.
        Toggling self.get_v_hat_grads drives the two phases.
        """
        self.mean_of_input = x.mean()
        if not self.is_weight:
            return x

        x_prev = x.detach()

        # Phase 1: STE + quant
        if not self.get_v_hat_grads:
            x_tanh = t.tanh(x)
            max_val = x_tanh.abs().max().clamp_min(1e-8)
            x_norm = (x_tanh / max_val + 1.0) * 0.5

            # surrogate on a
            x_s = Calc_grad_a_STE.apply(x_norm, self.a, self.name)

            # record prev‐step divisions and grads
            x_s = Save_prev_params.apply(
                x_s,              # x
                self.a,           # a
                self.strname,     # name
                x_norm.detach(),  # xdivs
                1.0,              # Qp  (pos bound)
                -1.0              # Qn  (neg bound)
            )

            # DoReFa uniform k‐bit
            levels = float(2**self.bit - 1)
            x_q = round_pass(x_s * levels) / levels
            x_q = x_q * 2.0 - 1.0
            x_q = x_q * max_val

            # clamp‐STE
            x_q = Clamp_STE.apply(x_q, x_prev, -max_val, max_val, self.a)

            # split gradient
            return split_grad.apply(x_q, x_prev, self.v_hat)

        # Phase 2: gather vdivs
        else:
            with t.no_grad():
                x_tanh = t.tanh(x)
                max_val = x_tanh.abs().max().clamp_min(1e-8)
                x_norm = (x_tanh / max_val + 1.0) * 0.5

                levels = float(2**self.bit - 1)
                vdivs = x_norm * levels
                save_gradients.update_vdivs(self.strname, vdivs)

                x_q = (round_pass(vdivs) / levels) * 2.0 - 1.0
                x_q = x_q * max_val

            return split_grad.apply(x_q, x_prev, self.v_hat)


    def forward_dorefa_analytical_second_version(self, x):
        """
        DoReFa‐style weight quant + analytical gSTE two‐phase forward.
        Activations remain full precision.
        Toggling self.get_v_hat_grads drives the two phases.
        """
        self.mean_of_input = x.mean()
        if not self.is_weight:
            return x

        x_prev = x.detach()

        # Phase 1: STE + quant
        if not self.get_v_hat_grads:
            x_tanh = t.tanh(x)
            max_val = x_tanh.abs().max().clamp_min(1e-8)
            x_norm = (x_tanh / max_val + 1.0) * 0.5

            # surrogate on a
            x_s = Calc_grad_a_STE.apply(x_norm, self.a, self.name)

            # record prev‐step divisions and grads
            x_s = Save_prev_params.apply(
                x_s,              # x
                self.a,           # a
                self.strname,     # name
                x_norm.detach(),  # xdivs
                1.0,              # Qp  (pos bound)
                -1.0              # Qn  (neg bound)
            )

            # DoReFa uniform k‐bit
            levels = float(2**self.bit - 1)
            x_q = round_pass(x_s * levels) / levels
            x_q = x_q * 2.0 - 1.0
            x_q = x_q * max_val

            # clamp‐STE
            x_q = Clamp_STE.apply(x_q, x_prev, -max_val, max_val, self.a)

            # split gradient
            #print("x_q is ",x_q/max_val)

            return split_grad.apply(x_q, x_prev, self.v_hat)

        # Phase 2: gather vdivs
        else:
            with t.no_grad():
                x_tanh = t.tanh(x)
                max_val = x_tanh.abs().max().clamp_min(1e-8)
                x_norm = (x_tanh / max_val + 1.0) * 0.5

                levels = float(2**self.bit - 1)
                vdivs = x_norm * levels
                save_gradients.update_vdivs(self.strname, vdivs)

                x_q = (round_pass(vdivs) / levels) * 2.0 - 1.0
                x_q = x_q * max_val
            
            #print("x_q is ",x_q/max_val)

            return split_grad.apply(x_q, x_prev, self.v_hat)

    def forward_dorefa_analytical_not_binary(self, x):
        """
        Two-phase DoReFa–gSTE forward inside LsqQuan.
        """
        # bypass activations
        if not self.is_weight:
            return x

        # stash pure input for split_grad
        x_prev = x.detach()

        # — normalize into [0,1] —
        x_tanh  = t.tanh(x)
        max_val = x_tanh.abs().max().clamp_min(1e-8).detach()
        x_norm  = (x_tanh / max_val + 1.0) * 0.5

        # quant levels
        levels = float(2 ** self.bit - 1)

        if not self.get_v_hat_grads:
            # — a) surrogate gradient on a —
            x_s = Calc_grad_a_STE.apply(x_norm, self.a, self.name)

            # — b) record integer divisions & incoming grad —
            xdivs_int = x_s.detach() * levels
            x_s = Save_prev_params.apply(
                x_s,           # x
                self.a,        # a
                self.strname,  # name
                xdivs_int,     # integer divisions
                levels,        # Qp
                0.0            # Qn
            )

            # — c) actual k-bit uniform quant + denorm —
            x_q = round_pass(x_s * levels) / levels
            x_q = (x_q * 2.0 - 1.0) * max_val

            # — d) clamp-STE mask —
            x_q = Clamp_STE.apply(
                x_q,           # i
                x_prev,        # x_parallel
                -max_val,      # min_val
                max_val,       # max_val
                self.a         # a
            )

            # — e) split gradient —
            #print("x_q is ",x_q)
            return split_grad.apply(x_q, x_prev, self.v_hat)

        else:
            # — Phase 2: record integer vdivs —
            with t.no_grad():
                xdivs_int = x_norm * levels
                save_gradients.update_vdivs(self.strname, xdivs_int)

                # match Phase 1 output
                x_q = round_pass(xdivs_int) / levels
                x_q = (x_q * 2.0 - 1.0) * max_val
            #print("x_q is ",x_q)
            return split_grad.apply(x_q, x_prev, self.v_hat)


    def forward_dorefa_analytical(self, x):#This might be better for the binary case implmenetaitng DOREFA more accuratly
        """
        Two-phase DoReFa–gSTE forward inside LsqQuan, with a proper binary (1-bit)
        branch that uses "sign(x) * mean_abs(x)" instead of the tanh→max→round pipeline.
        """
        # 1) Bypass if this layer is quantizing activations rather than weights
        if not self.is_weight:
            return x

        # 2) Stash a detached copy of x for use with split_grad later
        x_prev = x.detach()

        # 3) If bit == 1, do a proper DoReFa “binary” (sign × mean-abs) quantization,
        #    but keep all the same two-phase / STE / split_grad machinery.
        if self.bit == 1:
            # --- Compute mean absolute scale (avoid div-by-zero) ---
            mean_abs = x.abs().mean().clamp_min(1e-8)

            if not self.get_v_hat_grads:
                # (a) multiply incoming grad by 'a' (LSQ-style surrogate)
                x_s = Calc_grad_a_STE.apply(x, self.a, self.name)

                # (b) normalize to u = x/mean_abs and record divisions without cutting grad
                u = x_s / mean_abs.detach()
                u_prev = x_prev / mean_abs.detach()
                u = Save_prev_paramsPassthrough.apply(
                    u,            # normalized input
                    self.a,       # a
                    self.strname, # name
                    u.detach(),   # xdivs (continuous, signed)
                    1.0,          # Qp
                    -1.0          # Qn
                )

                # (c) LSQ-like clamp STE on pre-quant signal u in [-1, +1]
                u = Clamp_STE.apply(
                    u,            # i (will be clamped)
                    u_prev,       # x_parallel (detached)
                    -1.0,
                    1.0,
                    self.a
                )

                # (d) DoReFa binary quantization with STE: sign pass on u, then scale back
                u_q = sign_pass(u)
                x_q = u_q * mean_abs.detach()

                return split_grad.apply(x_q, x_prev, self.v_hat)

            else:
                # Phase 2: collect vdivs and match forward
                with t.no_grad():
                    eps = 1e-8
                    u = (x / mean_abs).detach()
                    # Store the reciprocal threshold: T = 1/|u|
                    vdivs_Qq = 1.0 / (u.abs() + eps)
                    save_gradients.update_vdivs(self.strname, vdivs_Qq)
                    x_q = t.sign(x) * mean_abs
                return split_grad.apply(x_q, x_prev, self.v_hat)

        # 4) Otherwise (bit > 1), fall back to your original k-bit pipeline:
        #    (“tanh → max → normalize to [0,1] → surrogate a grad → save bin indices →
        #     round → denormalize → clamp → split_grad”)
        #
        #    This is verbatim from your existing code, unchanged.
        #    You can compare side-by-side to ensure no typos were introduced.
        #
        # — normalize into [0,1] —
        x_tanh  = t.tanh(x)
        max_val = x_tanh.abs().max().clamp_min(1e-8).detach()
        x_norm  = (x_tanh / max_val + 1.0) * 0.5

        # quant levels = 2^k - 1
        levels = float(2 ** self.bit - 1)

        if not self.get_v_hat_grads:
            # — (a) surrogate gradient on a —
            x_s = Calc_grad_a_STE.apply(x_norm, self.a, self.name)

            # — (b) record integer divisions & incoming grad —
            xdivs_int = x_s.detach() * levels
            x_s = Save_prev_params.apply(
                x_s,           # x
                self.a,        # a
                self.strname,  # name
                xdivs_int,     # integer divisions
                levels,        # Qp
                0.0            # Qn
            )

            # — (c) actual k-bit uniform quant + denorm —
            x_q = round_pass(x_s * levels) / levels
            x_q = (x_q * 2.0 - 1.0) * max_val

            # — (d) clamp-STE mask —
            x_q = Clamp_STE.apply(
                x_q,           # i
                x_prev,        # x_parallel
                -max_val,      # min_val
                max_val,       # max_val
                self.a         # a
            )

            # — (e) split gradient —
            return split_grad.apply(x_q, x_prev, self.v_hat)

        else:
            # — Phase 2: record integer vdivs —
            with t.no_grad():
                xdivs_int = x_norm * levels
                save_gradients.update_vdivs(self.strname, xdivs_int)

                # match Phase 1 output
                x_q = round_pass(xdivs_int) / levels
                x_q = (x_q * 2.0 - 1.0) * max_val

            return split_grad.apply(x_q, x_prev, self.v_hat)


    def forward_delayed_updates(self, x):#original forward from lsq
        if self.per_channel:
            if self.thd_pos !=0:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            else:
                s_grad_scale=1.0
        else:
            if self.thd_pos !=0:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            else:
                s_grad_scale=1.0

        s_scale = grad_scale(self.s, s_grad_scale)

        if self.is_weight:
            

            x_parallel = x.detach()
            x_parallel = x_parallel / s_scale
            xdivs_save=x_parallel.detach()
            x_prev=x.detach()
            x = Calc_grad_a_STE.apply(x,self.a,self.name)
            x_prev = Save_prev_params.apply(x, self.a, self.strname, xdivs_save, self.thd_pos, self.thd_neg)#changed the position to be after calc_grad
            x = x / s_scale.detach()
            x = Clamp_STE.apply(x,x_parallel, self.thd_neg, self.thd_pos,self.a)
            x = round_pass(x)
            x = x * s_scale
            x = split_grad.apply(x,x_prev,self.v_hat)        
        else:
            x = x / s_scale

            x = t.clamp(x, self.thd_neg, self.thd_pos)
            x = round_pass(x)
            x = x * s_scale

        return x
    

    def forward_delayed_updates_meta_quant(self, x):#original forward from lsq
            if self.per_channel:
                if self.thd_pos !=0:
                    s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
                else:
                    s_grad_scale=1.0
            else:
                if self.thd_pos !=0:
                    s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
                else:
                    s_grad_scale=1.0

            s_scale = grad_scale(self.s, s_grad_scale)

            if self.is_weight:
                
                x_parallel = x.detach()
                x_parallel = x_parallel / s_scale
                xdivs_save=x_parallel.detach()
                x_prev=x.detach()
                x = Calc_grad_a_STE_Meta.apply(x,self.a,self.b,self.name)
                x = x / s_scale.detach()
                x = t.clamp(x, self.thd_neg, self.thd_pos)
                x = round_pass(x)
                x = x * s_scale
                x = split_grad.apply(x,x_prev,self.v_hat) 
                """x_parallel = x.detach()
                x_parallel = x_parallel / s_scale
                xdivs_save=x_parallel.detach()
                x_prev=x.detach()
                x = Calc_grad_a_STE_Meta.apply(x,self.a,self.b,self.name)
                x = x / s_scale.detach()
                x = t.clamp(x, self.thd_neg, self.thd_pos)
                x = round_pass(x)
                x = x * s_scale
                x = split_grad.apply(x,x_prev,self.v_hat)        """
            else:
                x = x / s_scale

                x = t.clamp(x, self.thd_neg, self.thd_pos)
                x = round_pass(x)
                x = x * s_scale

            return x

    def forward_all_times(self, x):#original forward from lsq
        
        if self.per_channel:
            if self.thd_pos !=0:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            else:
                s_grad_scale=1.0
        else:
            if self.thd_pos !=0:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            else:
                s_grad_scale=1.0

        s_scale = grad_scale(self.s, s_grad_scale)

        if self.is_weight:
            #print("check a value : ",self.a)
            #print("self.counter is : ",self.counter)

            x_parallel = x.detach()
            x_parallel = x_parallel / s_scale
            xdivs_save=x_parallel.detach()
            x_prev=x.detach()
            x = Calc_grad_a_STE.apply(x,self.a[self.counter%self.T],self.name)
            #if self.counter%self.T == 0:
            #    print("Now equals zero !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            #if (self.counter%self.T)%10== 0 or (self.counter%self.T)==self.T-2 or (self.counter%self.T)==self.T-1 or (self.counter%self.T)==self.T-3:
            #    print("check self.counterelf.T :",self.counter%self.T)
            #    if self.a.grad != None:
            #        print((self.a.grad[-1]).sum())
            #    else:
            #        print("None self.a[100].grad")

            #if self.a.grad != None:
            #    is_all_ones = t.all((self.a[-2]) == 1).item()
            #    print("check if all ones : ",is_all_ones)  # Output: True

            #print("self.a.size() : ",self.a.size())
            #print("self.a[self.counter%self.T].size() : ",self.a[self.counter%self.T].size())
            #print("check self a : ",self.a[1].sum())
            #x_prev = Save_prev_params.apply(x, 1.0, self.strname, xdivs_save, self.thd_pos, self.thd_neg)#changed the position to be after calc_grad
            #x_prev = Save_prev_params.apply(x, self.a, self.strname, xdivs_save, self.thd_pos, self.thd_neg)#changed the position to be after calc_grad
            x = x / s_scale.detach()
            x = Clamp_STE.apply(x,x_parallel, self.thd_neg, self.thd_pos,self.a[self.counter%self.T])
            #x = Clamp_STE.apply(x,x_parallel, self.thd_neg, self.thd_pos,self.a)
            x = round_pass(x)
            x = x * s_scale
            x = split_grad.apply(x,x_prev,self.v_hat)
            #print(self.counter)
            #print(self.T)
            if t.is_grad_enabled():
                self.counter+=1
            
        else:
            x = x / s_scale

            x = t.clamp(x, self.thd_neg, self.thd_pos)
            x = round_pass(x)
            x = x * s_scale

        return x


        

    def forward(self, x):
        
        #return self.forward_no_quantization(x)
        #return self.forward_quantized_init_fp32(x)
        #return self.forward_analytical_gSTE( x)
        use_do_re_fa=1
        if self.num_solution == -1:
            return self.forward_original_init_quan(x)
            return self.forward_original( x)
        
        elif self.num_solution == 0:
            if use_do_re_fa == 1:
                #return self.forward_dorefa_analytical_not_binary(x)
                return self.forward_dorefa_analytical(x)
            return self.forward_dorefa_analytical_not_binary(x)
            #return self.forward_analytical_gSTE( x)
        
        elif self.num_solution == 1:
            return self.forward_delayed_updates( x)
        elif self.num_solution == 1.5:
            return self.forward_delayed_updates_meta_quant(x)
        elif self.num_solution == 2:
            return self.forward_all_times( x)
        
        else:
            print("Solution not defined")
        

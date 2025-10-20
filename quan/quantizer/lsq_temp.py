#This file contains old implementaiton that I am saving for possible future use


import torch as t
import copy
import numpy as np


from .quantizer import Quantizer
from torch.autograd.function import InplaceFunction
from torch.autograd.variable import Variable




def grad_scale(x, scale):
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad


def round_pass(x):
    y = x.round()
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
        #print("first is: ", thd_learn, " and second: ", thd)

count_inst=0

class Custom_back_new(InplaceFunction):

    @staticmethod
    def forward(ctx, s,vdivs, Qp, Qn, a):
        #ctx._mask = s.eq(Qn)+s.eq(Qp)
        ctx.save_for_backward(a,s)
        ctx.Qp=Qp
        ctx.Qn=Qn
        return s

    @staticmethod
    def backward(ctx, grad_output):
        a,s = ctx.saved_tensors
        #grad_clone=grad_output.clone()
        #print("this is a : ",a)
        mask_pass= t.logical_not(grad_output.eq(ctx.Qn) + grad_output.eq(ctx.Qp))
        with t.enable_grad():
            #print(" a is: ",a)
            #grad_input = mask_pass * grad_output * a[0] +mask_pass * grad_output- grad_output
            grad_input=mask_pass * grad_output * a+mask_pass * grad_output- grad_output
            a_grad_temp = t.autograd.grad(grad_input.mean(), a)[0]
            a_grad=a_grad_temp* grad_input.mean()
            jac = t.autograd.functional.jvp(grad_input, s, t.ones_like(s))[1]
            jac_inv = t.pinverse(jac)
            ds_dL = jac_inv

            #inv = t.autograd.grad(grad_input, s, grad_outputs=-1 * t.ones_like(grad_input),allow_unused=True)[0]
            #print(" this is inv : ",inv)
            #print("grads are: ",a_grad )
            #if grad =qpqn pass normall
            #mask_pass=Variable(ctx._mask.type_as(grad_clone.data))
            #print(" mask is : ",mask_pass)
            #print(" a is : ", a[0])
            #grad_input=grad_clone

            #grad_input=t.where(mask_pass==1,grad_output,grad_output)
            #print(" grad_input : ", grad_input.mean()," a_grad_temp : ", a_grad_temp)

            #a_grad=t.autograd.grad(grad_input.mean(),a[0])[0]*grad_input.mean()
            #print("this is grad input : ",grad_input)
            #print("this is grad output : ", grad_input)
            return grad_input, None, None, None, a_grad
        #if mask_pass
        #print(" check how : ",mask_pass)
        #print("mask shape ",mask_pass.shape," grad_clone shape ",grad_clone.shape)

class Custom_back(InplaceFunction):

    @staticmethod
    def forward(ctx, s,vdivs, Qp, Qn, a):
        ctx.save_for_backward(a)
        ctx.Qp=Qp
        ctx.Qn=Qn
        return s

    @staticmethod
    def backward(ctx, grad_output):
        a = ctx.saved_tensors
        mask_pass= t.logical_not(grad_output.eq(ctx.Qn) + grad_output.eq(ctx.Qp))

        with t.enable_grad():
            grad_input=mask_pass * grad_output * a[0]+mask_pass * grad_output- grad_output
            a_grad=t.autograd.grad(grad_input.mean(), a[0])[0]* grad_input.mean()
            return grad_input, None, None, None, a_grad


class save_gradients():
    prev_grad={}

    @staticmethod
    def get_grad(name):
        return save_gradients.prev_grad[name]

    @staticmethod
    def update_grad(name,grad):
        save_gradients.prev_grad.update({name: grad})

class Custom_back_gdtuo(InplaceFunction):

    @staticmethod
    def forward(ctx, s,vdivs, Qp, Qn, a,name):
        ctx.save_for_backward(a)
        ctx.Qp=Qp
        ctx.Qn=Qn
        ctx.vdivs=vdivs
        ctx.name=name
        return s

    @staticmethod
    def backward(ctx, grad_output):
        a = ctx.saved_tensors

        mask_pass= t.logical_not(grad_output.eq(ctx.Qn) + grad_output.eq(ctx.Qp))
        #print(grad_output)
        if not isinstance(save_gradients.get_grad(ctx.name),int):
            #print("check this")
            #if (ctx.Qn in grad_output) or (ctx.Qp in grad_output):
            #    print("check1")
            #if (ctx.Qn in  save_gradients.get_grad(ctx.name)) or (ctx.Qp in  save_gradients.get_grad(ctx.name)):
            #    print("check2")
            vd=ctx.vdivs
            temp1=vd.gt(ctx.Qp)
            temp2 = vd.lt(ctx.Qn)
            intchek=t.where(temp2==1,grad_output,111)

            #if 1 in temp1 or 1 in temp2:
            #    print("check6 Qn is :",ctx.Qn," Qp is : ",ctx.Qp," intchek is : ",intchek)
            vd = grad_output
            temp1 = vd.le(0)
            temp2 = vd.ge(ctx.Qp)
            intchek=t.where(temp1==1,grad_output,111)
            #print("uhuhuh : ",temp1)
            #if 1 in temp1 or 1 in temp2:
            #    print("check4 Qn is :",ctx.Qn," Qp is : ",ctx.Qp," grad_output is : ",intchek)
        grad_input=mask_pass * grad_output * a[0]+mask_pass * grad_output- grad_output
        a_grad=-1*grad_input*save_gradients.get_grad(ctx.name)*0.01
        #a_grad=None
        #print(" a grad is - ",a_grad)
        save_gradients.update_grad(ctx.name,grad_output)
        return grad_input, None, None, None, a_grad,None


class Mult_Clamp(InplaceFunction):

    @staticmethod
    def forward(ctx, i, min_val, max_val, a):
        ctx._mask = (i.ge(min_val) * i.le(max_val))
        ctx.save_for_backward(a)
        return i.clamp(min_val, max_val)

    @staticmethod
    def backward(ctx, grad_output):
        a = ctx.saved_tensors
        mask = Variable(ctx._mask.type_as(grad_output.data))
        #print("checa : ",a)
        grad_clone=grad_output.clone()
        mask_new = Variable(ctx._mask.type_as(grad_clone.data))

        with t.enable_grad():
            temp=grad_output.mean()* a[0]
            grad_out=temp * mask
            temp2=t.autograd.grad(grad_out.mean(), a[0])[0]
            grad_thd = temp2*grad_out.mean()*1e8
            if not t.count_nonzero(mask)==mask.sum():
                print(" mask is: ",mask)
            #print("grad_out here : ", grad_output.mean()," temp2 here : ",temp2," but the mask is: ",mask)
        return grad_clone*mask_new, None, None,grad_thd

class Inspect_layer(InplaceFunction):

    def forward(ctx, s, vdivs, Qp, Qn, a, name):
        ctx.save_for_backward(s)
        ctx.Qp = Qp
        ctx.Qn = Qn
        ctx.vdivs = vdivs
        ctx.name = name
        return s

    @staticmethod
    def backward(ctx, grad_output):
        vdivsog, = ctx.saved_tensors
        # print(grad_output)
        if not isinstance(save_gradients.get_grad(ctx.name), int):
            # print("check this")
            # if (ctx.Qn in grad_output) or (ctx.Qp in grad_output):
            #    print("check1")
            # if (ctx.Qn in  save_gradients.get_grad(ctx.name)) or (ctx.Qp in  save_gradients.get_grad(ctx.name)):
            #    print("check2")
            vd = vdivsog
            temp1 = vd.gt(ctx.Qp)
            temp2 = vd.lt(ctx.Qn)
            intchek = t.where(temp2 == 1, grad_output, 111)
            checkprob=t.where(intchek.eq(111)==1,1, vd)

            if 1 in temp1:
                print("check3 Qn is :", ctx.Qn, " Qp is : ", ctx.Qp, " intchek is : ", intchek," check prob : ",checkprob)
            vd = grad_output
            temp1 = vd.le(0)
            temp2 = vd.ge(ctx.Qp)
            intchek = t.where(temp1 == 1, grad_output, 111)
            # print("uhuhuh : ",temp1)
            # if 1 in temp1 or 1 in temp2:
            #    print("check4 Qn is :",ctx.Qn," Qp is : ",ctx.Qp," grad_output is : ",intchek)
        #print("grad_out for inspect is: ",grad_output.lt(ctx.Qn).sum()+grad_output.gt(ctx.Qp).sum())
        #if grad_output.lt(ctx.Qn).sum() !=0:
        #    print(" check it : ",grad_output," check qn : ",ctx.Qn)
        return grad_output, None, None, None, None,None

class Inspect_layer2(InplaceFunction):

    def forward(ctx, s, vdivs, Qp, Qn, a, name):
        ctx.save_for_backward(s)
        ctx.Qp = Qp
        ctx.Qn = Qn
        ctx.vdivs = vdivs
        ctx.name = name

        return s

    @staticmethod
    def backward(ctx, grad_output):
        vdivsog, = ctx.saved_tensors
        # print(grad_output)
        print(" my size for : ", vdivsog.size()," my size bak : ", grad_output.size()," x/s size ",ctx.vdivs.size())
        if not isinstance(save_gradients.get_grad(ctx.name), int):
            # print("check this")
            # if (ctx.Qn in grad_output) or (ctx.Qp in grad_output):
            #    print("check1")
            # if (ctx.Qn in  save_gradients.get_grad(ctx.name)) or (ctx.Qp in  save_gradients.get_grad(ctx.name)):
            #    print("check2")
            vd = ctx.vdivs
            temp1 = vd.gt(ctx.Qp)
            temp2 = vd.lt(ctx.Qn)
            intchek = t.where(temp2 == 1, grad_output, 111)
            checkprob=t.where(intchek.eq(111)==1,1, vd)

            #if 1 in temp1:
            #    print("check3 Qn is :", ctx.Qn, " Qp is : ", ctx.Qp, " intchek is : ", intchek," check prob : ",checkprob)
            vd = grad_output
            temp1 = vd.le(0)
            temp2 = vd.ge(ctx.Qp)
            intchek = t.where(temp1 == 1, grad_output, 111)
            # print("uhuhuh : ",temp1)
            # if 1 in temp1 or 1 in temp2:
            #    print("check4 Qn is :",ctx.Qn," Qp is : ",ctx.Qp," grad_output is : ",intchek)
        #print("grad_out for inspect is: ",grad_output.lt(ctx.Qn).sum()+grad_output.gt(ctx.Qp).sum())
        #if grad_output.lt(ctx.Qn).sum() !=0:
        #    print(" check it : ",grad_output," check qn : ",ctx.Qn)
        return grad_output, None, None, None, None,None


class LsqQuan(Quantizer):
    def __init__(self, bit, all_positive=False, symmetric=False, per_channel=True):
        super().__init__(bit)
        global count_inst
        self.name = count_inst
        count_inst += 1
        save_gradients.update_grad(self.name,1)
        if all_positive:
            assert not symmetric, "Positive quantization cannot be symmetric"
            # unsigned activation is quantized to [0, 2^b-1]
            self.thd_neg = 0
            self.thd_pos = 2 ** bit - 1
        else:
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
        self.learn_Qn = True
        self.learn_thd_pos = t.nn.Parameter(t.tensor([self.thd_pos], dtype=t.float32))
        self.learn_thd_pos.retain_grad()

    def init_from(self, x, *args, **kwargs):
        if self.per_channel:
            self.s = t.nn.Parameter(
                x.detach().abs().mean(dim=list(range(1, x.dim())), keepdim=True) * 2 / (self.thd_pos ** 0.5))
        else:
            self.s = t.nn.Parameter(x.detach().abs().mean() * 2 / (self.thd_pos ** 0.5))

    def forward_new(self, x):

        if self.learn_Qn:
            if self.per_channel:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            else:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)

            w_q = LSQ.apply(x, self.s, self.a, s_grad_scale, self.thd_neg, self.thd_pos, self.name)

            return w_q
        else:
            if self.per_channel:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            else:
                s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
            s_scale = grad_scale(self.s, s_grad_scale)

            x = x / s_scale
            x = t.clamp(x, self.thd_neg, self.thd_pos)
            x = round_pass(x)
            x = x * s_scale
            return x
    def forward_v3(self, x):#with learn a v1
        #print("a val:", self.a)
        update_lists(self.a.detach(), 1, self.name)
        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        s_scale = grad_scale(self.s, s_grad_scale)
        x = x / s_scale
        x = Mult_Clamp.apply(x, self.thd_neg, self.thd_pos, self.a)
        x = round_pass(x)
        x = x * s_scale
        #output = funcgrad.apply(x, self.a)
        return x

    def forward(self, x):#with learn a gdtuo
        #print("s val:", self.s)
        #print("a val:", self.a)
        update_lists(self.a.detach(), 1, self.name)
        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        s_scale = grad_scale(self.s, s_grad_scale)
        ten1=(x / s_scale).detach()
        s_scale = Custom_back_gdtuo.apply(s_scale, ten1, self.thd_pos, self.thd_neg, self.a,self.name)
        s_scale_temp = Inspect_layer2.apply(s_scale, ten1, self.thd_pos, self.thd_neg, self.a,self.name)
        #print(" is equal : ", s_scale.size(), " sec : ", x.size())
        x = x / s_scale_temp
        #print(" new size : ", x.size())
        #x=Inspect_layer.apply(x, (x / s_scale).detach(), self.thd_pos, self.thd_neg, self.a,self.name)
        x = t.clamp(x, self.thd_neg, self.thd_pos)
        x = round_pass(x)
        x = x * s_scale
        return x


    def forward_original(self, x):#original forward
        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        s_scale = grad_scale(self.s, s_grad_scale)

        x = x / s_scale
        x = t.clamp(x, self.thd_neg, self.thd_pos)
        x = round_pass(x)
        x = x * s_scale
        return x
class LSQ(t.autograd.Function):
    @staticmethod
    def forward(ctx, weight, alpha ,a, g, Qn, Qp,name):
        #assert alpha > 0, 'alpha = {}'.format(alpha)
        ctx.save_for_backward(weight, alpha,a)
        ctx.other = g, Qn, Qp, name
        q_w = (weight / alpha).round().clamp(Qn, Qp)
        w_q = q_w * alpha
        return w_q

    @staticmethod
    def backward(ctx, grad_weight):
        with t.enable_grad():
            weight, alpha, a = ctx.saved_tensors
            g, Qn, Qp, name = ctx.other
            update_lists(a.detach(), 1, name)
            q_w = weight.detach() / alpha

            indicate_small = (q_w < Qn).float()
            #indicate_big = (q_w < Qp).float()

            indicate_big = (q_w > Qp).float()

            indicate_middle = t.ones(indicate_small.shape).to(indicate_small.device) - indicate_small - indicate_big

            #indicate_middle = 1.0 - indicate_small - indicate_big # Thanks to @haolibai

            #Original code:
            #grad_alpha = ((indicate_small * Qn + indicate_big * Qp + indicate_middle * (-q_w + q_w.round())) * grad_weight * g).sum().unsqueeze(dim=0)
            #Change:
            #grad_alpha = ((indicate_small * Qn + indicate_big * Qp + indicate_middle * (-q_w + q_w.round())) * grad_weight * g)
            grad_alpha_temp =(indicate_small * Qn + indicate_big * Qp + indicate_middle * (-q_w + q_w.round())*a)
            grad_alpha=( grad_alpha_temp* grad_weight * g)
            grad_weight = indicate_middle * grad_weight
            print(" checkgr: ", grad_alpha[0][0])
            grad_thd=t.autograd.grad(grad_alpha[0][0], a)[0]*grad_alpha.mean()
            #print("grad is value: ", indicate_big)

            if indicate_big[0][0]==0 and indicate_small[0][0]==0:
                print("grad is value: ",grad_thd)
            else:
                print("grad is zero: ",grad_thd)

            return grad_weight, grad_alpha, grad_thd, None, None, None, None


class LSQ_prev(t.autograd.Function):
    @staticmethod
    def forward(ctx, weight, alpha ,learn_thd, g, Qn, Qp,name):
        #assert alpha > 0, 'alpha = {}'.format(alpha)
        ctx.save_for_backward(weight, alpha,learn_thd)
        ctx.other = g, Qn, Qp, name
        q_w = (weight / alpha).round().clamp(Qn, Qp)
        w_q = q_w * alpha
        return w_q

    @staticmethod
    def backward(ctx, grad_weight):
        with t.enable_grad():
            weight, alpha, learn_thd = ctx.saved_tensors
            g, Qn, Qp, name = ctx.other
            update_lists(learn_thd.detach(), Qp, name)
            q_w = weight.detach() / alpha

            indicate_small = (q_w < Qn).float()
            #indicate_big = (q_w < Qp).float()

            indicate_big = (q_w > learn_thd).float()

            indicate_middle = t.ones(indicate_small.shape).to(indicate_small.device) - indicate_small - indicate_big

            #indicate_middle = 1.0 - indicate_small - indicate_big # Thanks to @haolibai

            #Original code:
            #grad_alpha = ((indicate_small * Qn + indicate_big * Qp + indicate_middle * (-q_w + q_w.round())) * grad_weight * g).sum().unsqueeze(dim=0)
            #Change:
            #grad_alpha = ((indicate_small * Qn + indicate_big * Qp + indicate_middle * (-q_w + q_w.round())) * grad_weight * g)
            grad_alpha_temp =(indicate_small * Qn + indicate_big * learn_thd + indicate_middle * (-q_w + q_w.round()))
            grad_alpha=( grad_alpha_temp* grad_weight * g)
            grad_weight = indicate_middle * grad_weight

            grad_thd=None
            #grad_thd=t.autograd.grad(grad_alpha.mean(), learn_thd)[0]*grad_alpha.mean()

            return grad_weight, grad_alpha, grad_thd, None, None, None, None

import torch as t
import copy
import numpy as np


from .quantizer import Quantizer
from torch.autograd.function import InplaceFunction
from torch.autograd.variable import Variable

def grad_scale(x, scale):
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad


def round_pass(x):
    y = x.round()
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
    def forward(ctx, x , x_prev):

        return x

    @staticmethod
    def backward(ctx, grad_output):

        return grad_output ,grad_output

class Save_prev_params(InplaceFunction):

    @staticmethod
    def forward(ctx, x , a,name,xdivs,Qp,Qn):
        ctx.save_for_backward(a,xdivs)
        ctx.name=name
        ctx.Qp=Qp
        ctx.Qn=Qn

        return x

    @staticmethod
    def backward(ctx, grad_output):
        a,xdivs=ctx.saved_tensors
        sdivx=1/xdivs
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

        return None , None, None,None,None,None

class Calc_grad_a_STE(InplaceFunction):

    @staticmethod
    def forward(ctx, x , a,name):
        ctx.save_for_backward(a)
        ctx.name=name
        return x

    @staticmethod
    def backward(ctx, grad_output):
        a, = ctx.saved_tensors

        a_grad = -1 * (grad_output * a) * save_gradients.get_grad(ctx.name).cuda()*save_gradients.get_mult(ctx.name).cuda() * 0.01

        #where_flip = t.where(t.sign(grad_output).ne(t.sign(save_gradients.get_grad_for_flip(ctx.name))), 1, 0)
        #new_flip_count = t.where(where_flip.eq(1), save_gradients.get_flip_count(ctx.name) + 1, 0)
        #save_gradients.update_flip_count(ctx.name,new_flip_count)

        #save_gradients.update_grad_for_flip(ctx.name,grad_output * a)
        return grad_output * a, a_grad, None

class Clamp_STE(InplaceFunction):

    @staticmethod
    def forward(ctx, i,x_parallel, min_val, max_val,a):
        #ctx._mask1 = (i.ge(min_val/a) * i.le(max_val/a))
        maxdiva = max_val / a
        mindiva = min_val / a
        ctx._mask1 = i.ge(mindiva) * i.le(maxdiva)
        ctx._mask2 = (x_parallel.ge(min_val) * x_parallel.le(max_val))
        return i.clamp(min_val, max_val)

    @staticmethod
    def backward(ctx, grad_output):

        mask1 = Variable(ctx._mask1.type_as(grad_output.data))

        mask2 = Variable(ctx._mask2.type_as(grad_output.data))
        return grad_output * mask1,grad_output * mask2, None, None,None


class save_gradients():
    prev_grad={}
    prev_mult={}
    prev_grad_for_flip={}
    flip_count={}

    @staticmethod
    def get_mult(name):
        return save_gradients.prev_mult[name]

    @staticmethod
    def update_mult(name, mult):
        save_gradients.prev_mult.update({name: mult})

    @staticmethod
    def get_grad(name):
        return save_gradients.prev_grad[name]

    @staticmethod
    def update_grad(name,grad):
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
        count_inst += 1
        save_gradients.update_grad(self.name,t.nn.Parameter(t.zeros(1)))
        save_gradients.update_mult(self.name, t.nn.Parameter(t.zeros(1)))
        self.is_weight=False
        self.mean_of_input=0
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
        self.learn_Qn = True
        self.prev_x=t.zeros(1,device ="cuda")
        self.direction=t.zeros(1,device ="cuda")
        self.osc_counter=t.zeros(1,device ="cuda")

    def init_from(self, x, *args, **kwargs):
        if self.per_channel:
            self.s = t.nn.Parameter(
                x.detach().abs().mean(dim=list(range(1, x.dim())), keepdim=True) * 2 / (self.thd_pos ** 0.5))
            #print("check dim : ",x.size()," check size : ",x.size())
            self.is_weight=True
            self.a=t.nn.Parameter(t.ones(x.size()))
        else:
            self.s = t.nn.Parameter(x.detach().abs().mean() * 2 / (self.thd_pos ** 0.5))
            self.a = t.nn.Parameter(t.ones(1))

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
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        s_scale = grad_scale(self.s, s_grad_scale)

        x = x / s_scale
        x = t.clamp(x, self.thd_neg, self.thd_pos)
        x = round_pass(x)
        x = x * s_scale
        return x

    def forward_no_quantization(self, x):#no quantization
        return x


    def forward(self, x):#with learn a gdtuo
        #learn STE
        self.mean_of_input=x.mean()
        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        s_scale = grad_scale(self.s, s_grad_scale)

        if self.is_weight:
            #self.check_oscillations(x)

            x_parallel = x.detach()
            x_parallel = x_parallel / s_scale
            xdivs_save=x_parallel.detach()
            x_prev = Save_prev_params.apply(x, self.a, self.name, xdivs_save, self.thd_pos, self.thd_neg)
            x = Calc_grad_a_STE.apply(x,self.a,self.name)

            x = x / s_scale.detach()
            x = Clamp_STE.apply(x,x_parallel, self.thd_neg, self.thd_pos,self.a)
            x = round_pass(x)
            x = x * s_scale
            x = split_grad.apply(x,x_prev)

        else:
            x = x / s_scale

            x = t.clamp(x, self.thd_neg, self.thd_pos)
            x = round_pass(x)
            x = x * s_scale

        return x


    def forward(self, x):#with learn a gdtuo generalized optimizer
        #learn STE
        self.mean_of_input=x.mean()
        if self.per_channel:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        else:
            s_grad_scale = 1.0 / ((self.thd_pos * x.numel()) ** 0.5)
        s_scale = grad_scale(self.s, s_grad_scale)

        if self.is_weight:
            #self.check_oscillations(x)

            x_parallel = x.detach()
            x_parallel = x_parallel / s_scale
            xdivs_save=x_parallel.detach()
            x_prev = Save_prev_params.apply(x, self.a, self.name, xdivs_save, self.thd_pos, self.thd_neg)
            x = Calc_grad_a_STE.apply(x,self.a,self.name)

            x = x / s_scale.detach()
            x = Clamp_STE.apply(x,x_parallel, self.thd_neg, self.thd_pos,self.a)
            x = round_pass(x)
            x = x * s_scale
            x = split_grad.apply(x,x_prev)

        else:
            x = x / s_scale

            x = t.clamp(x, self.thd_neg, self.thd_pos)
            x = round_pass(x)
            x = x * s_scale

        return x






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

        #return t.zeros(ctx.sizex).cuda() , t.zeros(ctx.sizea).cuda(), None,None,None,None
        return t.zeros(ctx.sizex).cuda() , t.zeros(ctx.sizea).cuda(), None,None,None,None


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
        #return grad_output.detach()*a_grad.detach(), None,t.zeros(ctx.sizex).cuda(),None
        return t.ones(a_grad.shape).cuda(), None,t.zeros(ctx.sizex).cuda(),None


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
        return a*grad_output.detach(), t.zeros(a.shape).cuda(), t.zeros(b.shape).cuda(), None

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
        return grad_output * mask1,grad_output * mask2, None, None,t.zeros(ctx.shapea).cuda()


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

    def forward_no_quantization(self, x):#no quantization
        return x

    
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
            # --- Compute the layer's mean absolute value of *raw* weights ---
            #    (Use clamp_min(1e-8) to avoid divide-by-zero if all x == 0.)
            mean_abs = x.abs().mean().clamp_min(1e-8).detach()

            # --- Phase 1 vs Phase 2 switch, exactly as in your existing code ---
            if not self.get_v_hat_grads:
                # (a) Surrogate gradient on the scale 'a' (even though we don't truly need 'a'
                #     in the *pure* DoReFa binary formula, we keep it here to match your gSTE style.)
                x_s = Calc_grad_a_STE.apply(x, self.a, self.name)

                # (b) Use continuous, symmetric divisions aligned with LSQ/gSTE logic:
                #     xdivs_cont = (x_s / mean_abs), Qp=+1, Qn=−1
                xdivs_cont = (x_s / mean_abs).detach()
                x_s = Save_prev_params.apply(
                    x_s,           # input
                    self.a,        # scale 'a'
                    self.strname,  # name/key for saving
                    xdivs_cont,    # continuous divisions (signed)
                    1.0,           # Qp = +1
                    -1.0           # Qn = −1
                )

                # (c) Now do the actual 1-bit quantization: sign(x_s) * mean_abs
                x_q = t.sign(x_s) * mean_abs

                # (d) Clamp (with STE) so that x_q ∈ [−mean_abs, +mean_abs]
                x_q = Clamp_STE.apply(
                    x_q,        # quantized output
                    x_prev,     # original x (for gradient splitting)
                    -mean_abs,  # min val
                    +mean_abs,  # max val
                    self.a      # scale 'a' (passed in to Clamp_STE)
                )

                # (e) Finally, split the gradient between “weight path” and “v_hat path”
                return split_grad.apply(x_q, x_prev, self.v_hat)

            else:
                # --- Phase 2: Record continuous symmetric divisions under torch.no_grad() ---
                with t.no_grad():
                    xdivs_cont = (x / mean_abs).detach()
                    # vdivs_Qq = |x| / mean_abs (maps sign to Qp/Qn=±1)
                    vdivs_Qq = xdivs_cont.abs()
                    save_gradients.update_vdivs(self.strname, vdivs_Qq)

                    # Match Phase 1's final x_q exactly:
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
        use_do_re_fa=1
        if self.num_solution == -1:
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

        #return t.zeros(ctx.sizex).cuda() , t.zeros(ctx.sizea).cuda(), None,None,None,None
        return t.zeros(ctx.sizex).cuda() , t.zeros(ctx.sizea).cuda(), None,None,None,None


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
        return grad_output, t.zeros(ctx.sizea).cuda(), None, None, None, None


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
        #return grad_output.detach()*a_grad.detach(), None,t.zeros(ctx.sizex).cuda(),None
        return t.ones(a_grad.shape).cuda(), None,t.zeros(ctx.sizex).cuda(),None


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
        return a*grad_output.detach(), t.zeros(a.shape).cuda(), t.zeros(b.shape).cuda(), None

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
        return grad_output * mask1,grad_output * mask2, None, None,t.zeros(ctx.shapea).cuda()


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

    def forward_no_quantization(self, x):#no quantization
        return x

    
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
                    u = (x / mean_abs).detach()
                    vdivs_Qq = u.abs()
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
        use_do_re_fa=1
        if self.num_solution == -1:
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
        

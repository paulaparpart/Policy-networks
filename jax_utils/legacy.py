#%% LSTM CODE ADJUSTED FROM ROBERT LANGE'S TUTORIAL:


#%%

def LSTM(out_dim,weight_init = glorot_normal(),bias_init = normal()):
    """Defines an LSTM to be used with STAX.
    API requires an init_fun and an apply_fun"""

    def init_fun(rng,input_shape):
        """Initializes the LSTM layer
        input_shape: Tuple (batch_size,hidden_dims,input_dims)
        """
        hidden_state = bias_init(rng, (input_shape[0],out_dim,2))
        #cell_state   = bias_init(rng, (input_shape[0],out_dim))

        # Init the forget gates
        key1,key2,key3 = random.split(rng,num=3)
        forget_W, forget_U, forget_b = (
            weight_init(key1, (input_shape[2], out_dim)),
            weight_init(key2, (out_dim,out_dim)),
            bias_init(key3, (out_dim,)),)
        
        # Init the input gates
        key1,key2,key3 = random.split(rng,num=3)
        input_W, input_U, input_b = (
            weight_init(key1, (input_shape[2], out_dim)),
            weight_init(key2, (out_dim,out_dim)),
            bias_init(key3, (out_dim,)),)

        # Init the cell gates
        key1,key2,key3 = random.split(rng,num=3)
        cell_W, cell_U, cell_b = (
            weight_init(key1, (input_shape[2], out_dim)),
            weight_init(key2, (out_dim,out_dim)),
            bias_init(key3, (out_dim,)),)

        # Init the output gates
        key1,key2,key3 = random.split(rng,num=3)
        output_W, output_U, output_b = (
            weight_init(key1, (input_shape[2], out_dim)),
            weight_init(key2, (out_dim,out_dim)),
            bias_init(key3, (out_dim,)),)

        output_shape = (input_shape[0], input_shape[1], out_dim)

        return (output_shape,
            (hidden_state,
            (forget_W, forget_U, forget_b),
            (input_W, input_U, input_b),
            (cell_W, cell_U, cell_b),
            (output_W, output_U, output_b)))

    def apply_fun(params, inputs, **kwargs):
            """Loops over timesteps"""
            h = params[0] # initial hidden state (entry 0 axis 2) and cell state (entry 1 axis 2) 

            def single_step(params, state, inp):
                """Single step update"""
                hidden = state[:,:,0]
                cell = state[:,:,1]

                _,(forget_W, forget_U, forget_b),(input_W, input_U, input_b),(cell_W, cell_U, cell_b),(out_W, out_U, out_b) = params

                # Flow through the LSTM cells:
                f = sigmoid(np.matmul(inp,forget_W) + np.matmul(hidden, forget_U) + forget_b)
                i = sigmoid(np.matmul(inp,input_W) + np.matmul(hidden, input_U) + input_b)
                o = sigmoid(np.matmul(inp, out_W) + np.matmul(hidden, out_U) + out_b)
                c = tanh(np.matmul(inp, cell_W) + np.matmul(hidden, cell_U) + cell_b)

                # Combine output and cell streams:
                hid    = np.multiply(f,cell) + np.multiply(i,c)
                cell   = np.multiply(o,tanh(cell)) 
                new    = np.stack((hid,cell),2)
                hidden = new

                return hidden, hidden

            # Move timeaxis for scan function
            inputs = np.moveaxis(inputs, 1, 0)
            f = partial(single_step, params)
            _, h_new = lax.scan(f, h, inputs)

            return h_new

    return init_fun, apply_fun

#%%

#%%

# Old LSTM code:

def LSTM_new(out_dim,weight_init = glorot_normal(),bias_init = normal()):
    """Defines an LSTM to be used with STAX.
    API requires an init_fun and an apply_fun"""

    def init_fun(rng,input_shape):
        """Initializes the LSTM layer
        input_shape: Tuple (batch_size,hidden_dims,input_dims)
        """
        hidden_state = bias_init(rng, (1,out_dim,2))
        #hidden_state = bias_init(rng, (input_shape[0],out_dim,2))
        #cell_state   = bias_init(rng, (input_shape[0],out_dim))

        print('I am getting this shape: ' + str(input_shape))

        # Init the forget gates
        key1,key2,key3 = random.split(rng,num=3)
        forget_W, forget_U, forget_b = (
            weight_init(key1, (input_shape[1], out_dim)),
            weight_init(key2, (out_dim,out_dim)),
            bias_init(key3, (out_dim,)),)
        
        # Init the input gates
        key1,key2,key3 = random.split(rng,num=3)
        input_W, input_U, input_b = (
            weight_init(key1, (input_shape[1], out_dim)),
            weight_init(key2, (out_dim,out_dim)),
            bias_init(key3, (out_dim,)),)

        # Init the cell gates
        key1,key2,key3 = random.split(rng,num=3)
        cell_W, cell_U, cell_b = (
            weight_init(key1, (input_shape[1], out_dim)),
            weight_init(key2, (out_dim,out_dim)),
            bias_init(key3, (out_dim,)),)

        # Init the output gates
        key1,key2,key3 = random.split(rng,num=3)
        output_W, output_U, output_b = (
            weight_init(key1, (input_shape[1], out_dim)),
            weight_init(key2, (out_dim,out_dim)),
            bias_init(key3, (out_dim,)),)

        output_shape = (input_shape[0], input_shape[1], out_dim)

        return (output_shape,
            (hidden_state,
            (forget_W, forget_U, forget_b),
            (input_W, input_U, input_b),
            (cell_W, cell_U, cell_b),
            (output_W, output_U, output_b)))

    def apply_fun(params, inputs, **kwargs):
            """Loops over timesteps"""
            #h = params[0] # initial hidden state (entry 0 axis 2) and cell state (entry 1 axis 2) 

            h, inputs = inputs # split input into hidden state and inputs
            
            #print('Original Input is shape: ' + str(inputs.shape))

            def single_step(params, state, inp):
                """Single step update"""
                hidden = state[:,:,0]
                cell = state[:,:,1]

                _,(forget_W, forget_U, forget_b),(input_W, input_U, input_b),(cell_W, cell_U, cell_b),(out_W, out_U, out_b) = params

                #print('Input is shape: ' + str(inp.shape))
                #print('Hidden is shape: ' + str(hidden.shape))
                #print('W is shape: ' + str(forget_W.shape))

                # Flow through the LSTM cells:
                f = sigmoid(np.matmul(inp,forget_W) + np.matmul(hidden, forget_U) + forget_b)
                i = sigmoid(np.matmul(inp,input_W) + np.matmul(hidden, input_U) + input_b)
                o = sigmoid(np.matmul(inp, out_W) + np.matmul(hidden, out_U) + out_b)
                c = tanh(np.matmul(inp, cell_W) + np.matmul(hidden, cell_U) + cell_b)

                # Combine output and cell streams:
                hid    = np.multiply(f,cell) + np.multiply(i,c)
                cell   = np.multiply(o,tanh(cell)) 
                new    = np.stack((hid,cell),2)
                hidden = new

                return hidden, hidden

            # Move timeaxis for scan function
            #inputs = np.moveaxis(inputs, 1, 0)
            f = partial(single_step, params)
            _, h_new = lax.scan(f, h, inputs)

            #return h_new[:,:,:,0]
            return h_new

    return init_fun, apply_fun


#%%

# %% UTILITIES FOR THE INTRINSIC REWARD IMPLEMENTATION

def define_unroll_eta_tp1(apply_intrinsic,apply_lifetime,apply_intrinsic_readout,apply_lifetime_readout):

    def unroll_eta_tp1(eta,core_state,rollout):
        intrinsic_eta = swap_params(eta[0],core_state[0],5,0)
        intrinsic_readout = eta[1]
        lifetime_eta = swap_params(eta[2],core_state[1],5,0)
        lifetime_readout = eta[3]

        # Unroll intrinsic
        intrinsic_output = apply_intrinsic(intrinsic_eta,rollout).squeeze()
        new_core1 = np.expand_dims(intrinsic_output[-1,:,:],0)
        intrinsic_reward = apply_intrinsic_readout(intrinsic_readout,intrinsic_output[:,:,0])

        # Unroll lifetime value
        lifetime_output = apply_lifetime(lifetime_eta,rollout).squeeze()
        new_core2 = np.expand_dims(lifetime_output[-1,:,:],0)
        lifetime_value = apply_lifetime_readout(lifetime_readout,lifetime_output[:,:,0])

        new_core_state = (new_core1, new_core2)

        return ((intrinsic_reward,lifetime_value),new_core_state)

    return unroll_eta_tp1